#!/usr/bin/env python3
"""Test terrain : vérifie la monture et la caméra réelles, étape par étape.

    python field_test.py                      # OmniSim + ASCOM Remote sur ce PC
    python field_test.py --only camera        # seulement la caméra (ou --only mount)
    python field_test.py --servers 192.168.1.20:11111

Chaque étape affiche [OK], [ATTENTION], [ÉCHEC] ou [SAUTÉ], puis le script continue.
Tout est enregistré dans un dossier terrain_<date>/ :
  rapport.md      résumé des étapes
  journal.txt     tout ce qui s'est affiché
  monture.csv     position de la monture chaque seconde (utile pour le LSTM)
  images/         les poses FITS

SÉCURITÉ, surtout de jour : le script refuse tout pointage à moins de --sun-margin degrés du
Soleil, mais un pointage ne suit pas une ligne droite et peut passer devant lui.
Garder le bouchon sur le tube pendant tous les mouvements.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import math
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from startracker_devices import (Axis, Coordinates, DeviceError, DeviceKind, Devices, Epoch,
                                 GuideDirection, Mount, NotSupported, OperationAborted, TrackingMode,
                                 read_fits)
from startracker_devices.coords import (altitude_deg, local_sidereal_time, separation_deg,
                                        sun_position)

OK, WARN, FAIL, SKIP = "OK", "ATTENTION", "ÉCHEC", "SAUTÉ"


class Run:
    def __init__(self, out_dir: Path, assume_yes: bool) -> None:
        self.dir = out_dir
        (out_dir / "images").mkdir(parents=True, exist_ok=False)
        self.journal = open(out_dir / "journal.txt", "w", encoding="utf-8")
        self.assume_yes = assume_yes
        self.results: list[tuple[str, str, str, float]] = []
        self.current = "démarrage"

    def say(self, msg: str = "") -> None:
        line = f"{dt.datetime.now():%H:%M:%S}  {msg}" if msg else ""
        print(line, flush=True)
        self.journal.write(line + "\n")
        self.journal.flush()

    def confirm(self, question: str) -> bool:
        if self.assume_yes:
            self.say(f"{question} -> oui (--yes)")
            return True
        answer = input(f"\n>>> {question} [o/N] ").strip().lower()
        self.journal.write(f">>> {question} -> {answer}\n")
        return answer in ("o", "oui", "y", "yes")

    def step(self, name: str, fn: Callable[[], tuple[str, str]]) -> str:
        """Lance une étape. fn renvoie (statut, détail) ; une exception = ÉCHEC."""
        self.current = name
        self.say()
        self.say(f"── {name}")
        t0 = time.monotonic()
        try:
            status, detail = fn()
        except KeyboardInterrupt:
            raise
        except NotSupported as e:
            status, detail = SKIP, f"non supporté par l'appareil : {e.detail}"
        except DeviceError as e:
            status, detail = FAIL, f"{type(e).__name__} : {e.detail}"
        except Exception as e:                      # bug inattendu : on le garde pour le corriger
            status, detail = FAIL, f"{type(e).__name__} : {e}"
            self.journal.write(traceback.format_exc())
        dur = time.monotonic() - t0
        self.results.append((name, status, detail, dur))
        self.say(f"[{status}] {detail}  ({dur:.1f} s)")
        return status

    def write_report(self, header: str) -> None:
        lines = [f"# Test terrain du {dt.datetime.now():%d/%m/%Y à %H:%M}", "", header, "",
                 "| Étape | Résultat | Détail | Durée |", "|---|---|---|---|"]
        for name, status, detail, dur in self.results:
            lines.append(f"| {name} | {status} | {detail.replace('|', '/')} | {dur:.1f} s |")
        counts = {s: sum(1 for r in self.results if r[1] == s) for s in (OK, WARN, FAIL, SKIP)}
        lines += ["", " · ".join(f"{s} : {n}" for s, n in counts.items())]
        (self.dir / "rapport.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


class MountLogger(threading.Thread):
    """Enregistre l'état de la monture chaque seconde, avec sa propre connexion HTTP."""

    FIELDS = ["utc", "etape", "ra_h", "dec_deg", "epoque", "alt_deg", "az_deg", "temps_sideral_h",
              "pilier", "suivi", "mode_suivi", "pointage", "parquee", "impulsion"]

    def __init__(self, mount: Mount, run: Run, interval_s: float = 1.0) -> None:
        super().__init__(daemon=True)
        self.mount = Mount(mount.info_ref)        # objet séparé : pas de session HTTP partagée
        self.session, self.interval = run, interval_s   # (self.run est la méthode du thread)
        self.stop_evt = threading.Event()
        self.rows = self.errors = 0

    def run(self) -> None:  # noqa: D401 (nom imposé par threading)
        with open(self.run_dir() / "monture.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(self.FIELDS)
            while not self.stop_evt.is_set():
                t0 = time.monotonic()
                try:
                    s = self.mount.state()
                    w.writerow([s.timestamp.isoformat(), self.session.current, f"{s.coordinates.ra_hours:.7f}",
                                f"{s.coordinates.dec_degrees:.6f}", s.coordinates.epoch.value,
                                f"{s.altitude_deg:.4f}", f"{s.azimuth_deg:.4f}", f"{s.sidereal_time_hours:.6f}",
                                s.side_of_pier.value, int(s.tracking), s.tracking_mode.value, int(s.slewing),
                                int(s.parked), int(s.pulse_guiding)])
                    f.flush()
                    self.rows += 1
                except Exception:
                    self.errors += 1
                self.stop_evt.wait(max(0.0, self.interval - (time.monotonic() - t0)))

    def run_dir(self) -> Path:
        return self.session.dir

    def stop(self) -> None:
        self.stop_evt.set()
        self.join(timeout=5)


# ───────────────────────── Monture ─────────────────────────

def arcsec(deg: float) -> float:
    return deg * 3600.0


def pick_targets(here: Coordinates, lat: float, lst: float, sun: Coordinates,
                 min_alt: float, margin: float) -> list[Coordinates]:
    """Deux cibles sûres (haut dans le ciel, loin du Soleil) : A proche de la position actuelle,
    B à environ 30° de A. Coordonnées JNow."""
    cands = []
    for ha10 in range(-40, 41, 5):                       # angle horaire -4 h à +4 h
        for dec in range(-80, 81, 5):
            c = Coordinates((lst - ha10 / 10.0) % 24.0, float(dec), Epoch.JNOW)
            if altitude_deg(c, lat, lst) < min_alt + 10:   # marge : le ciel tourne pendant le test
                continue
            if separation_deg(c, sun) < margin + 5:
                continue
            cands.append(c)
    if not cands:
        return []
    a = min(cands, key=lambda c: separation_deg(c, here))
    b = min(cands, key=lambda c: abs(separation_deg(c, a) - 30.0))
    return [a, b, a]


def check_target(t: Coordinates, mount: Mount, lat: float, min_alt: float, margin: float) -> None:
    st = mount.state()
    sun = sun_position()
    sep = separation_deg(t, sun)
    alt = altitude_deg(t, lat, st.sidereal_time_hours)
    if sep < margin:
        raise RuntimeError(f"cible à {sep:.0f}° du Soleil (minimum {margin:.0f}°) : pointage refusé")
    if alt < min_alt:
        raise RuntimeError(f"cible à {alt:.0f}° de hauteur (minimum {min_alt:.0f}°) : pointage refusé")


def mount_tests(run: Run, devs: Devices, args) -> Optional[Mount]:
    mounts = devs.list_devices(DeviceKind.MOUNT)
    if not mounts:
        run.step("Monture trouvée", lambda: (FAIL, "aucune monture : ASCOM Remote est-il démarré avec la monture ?"))
        return None
    info_ref = mounts[0]
    if len(mounts) > 1:
        run.say(f"Plusieurs montures, j'utilise la première : {[m.name for m in mounts]}")
    mount = devs.mount(info_ref.id)
    ctx: dict = {}

    def connect():
        mount.connect()
        i = mount.info()
        ctx["info"] = i
        caps = [k for k in ("can_slew", "can_sync", "can_park", "can_unpark", "can_pulse_guide",
                            "can_set_tracking", "can_set_custom_rate", "can_move_axis") if getattr(i, k)]
        missing = [k for k in ("can_slew", "can_pulse_guide", "can_set_tracking") if not getattr(i, k)]
        detail = f"{info_ref.name} ({info_ref.id}), repère {i.native_epoch.value}, capacités : {', '.join(caps)}"
        return (WARN, detail + f" ; MANQUE : {', '.join(missing)}") if missing else (OK, detail)

    if run.step("Connexion monture", connect) == FAIL:
        return None
    info = ctx["info"]

    logger = MountLogger(mount, run)
    logger.start()
    ctx["logger"] = logger

    def clock_and_site():
        st = mount.state()
        lat, lon = info.site_latitude_deg, info.site_longitude_deg
        if lat is None or lon is None:
            return WARN, "la monture ne donne pas son lieu : pointages de sécurité impossibles"
        pc_lst = local_sidereal_time(lon)
        diff_min = ((st.sidereal_time_hours - pc_lst + 12) % 24 - 12) * 60
        sun = sun_position()
        sun_alt = altitude_deg(sun, lat, pc_lst)
        ctx["sun_alt"] = sun_alt
        detail = (f"lieu {lat:.3f}°, {lon:.3f}° ; temps sidéral monture vs PC : {diff_min:+.1f} min ; "
                  f"Soleil à {sun_alt:.0f}° de hauteur")
        if abs(diff_min) > 2:
            return WARN, detail + " -> régler la date, l'heure et la longitude de la monture"
        if abs(lat) < 0.01 and abs(lon) < 0.01:
            return WARN, detail + " -> lieu à 0°/0° : la monture n'est probablement pas configurée"
        return OK, detail

    run.step("Horloge et lieu de la monture", clock_and_site)
    if ctx.get("sun_alt", -90) > -6:
        run.say("!!! IL FAIT JOUR : le Soleil est au-dessus de l'horizon. Bouchon sur le tube pendant les mouvements.")

    def unpark_track():
        st = mount.unpark()
        st = mount.set_tracking(TrackingMode.SIDEREAL)
        if not st.tracking:
            return FAIL, "le suivi ne s'est pas activé"
        return OK, f"suivi {st.tracking_mode.value}, position AD {st.coordinates.ra_hours:.4f} h Dec {st.coordinates.dec_degrees:.3f}°"

    if run.step("Déparcage et suivi sidéral", unpark_track) == FAIL:
        return mount

    def tracking_stability():
        a = mount.state().coordinates
        time.sleep(10)
        b = mount.state().coordinates
        dra = ((b.ra_hours - a.ra_hours + 12) % 24 - 12) * 15 * 3600 * math.cos(math.radians(a.dec_degrees))
        ddec = arcsec(b.dec_degrees - a.dec_degrees)
        detail = f"dérive en 10 s : AD {dra:+.1f}\", Dec {ddec:+.1f}\""
        return (OK, detail) if abs(dra) < 15 and abs(ddec) < 15 else (WARN, detail + " (attendu : quasi nul)")

    run.step("Stabilité du suivi (10 s)", tracking_stability)

    lat = info.site_latitude_deg
    if args.skip_slew or lat is None:
        run.step("Pointages", lambda: (SKIP, "--skip-slew" if args.skip_slew else "lieu inconnu"))
    elif not run.confirm("Le BOUCHON est-il sur le tube et la zone autour de la monture dégagée ?"):
        run.step("Pointages", lambda: (SKIP, "refusé par l'opérateur"))
    else:
        def slews():
            st = mount.state()
            targets = pick_targets(st.coordinates, lat, st.sidereal_time_hours, sun_position(),
                                   args.min_alt, args.sun_margin)
            if not targets:
                return SKIP, "aucune cible sûre (Soleil trop haut ou lieu incohérent)"
            errs, durs = [], []
            for i, t in enumerate(targets, 1):
                check_target(t, mount, lat, args.min_alt, args.sun_margin)
                run.say(f"   pointage {i}/{len(targets)} vers AD {t.ra_hours:.3f} h, Dec {t.dec_degrees:.1f}° (JNow)")
                t0 = time.monotonic()
                st = mount.slew_to(t.ra_hours, t.dec_degrees, Epoch.JNOW, timeout_s=240)
                durs.append(time.monotonic() - t0)
                got = mount.state(epoch=Epoch.JNOW).coordinates
                errs.append(arcsec(separation_deg(got, t)))
                run.say(f"   arrivée en {durs[-1]:.0f} s, écart {errs[-1]:.0f}\", pilier {st.side_of_pier.value}")
            detail = f"{len(targets)} pointages, écart max {max(errs):.0f}\", durée max {max(durs):.0f} s"
            return (OK, detail) if max(errs) < 120 else (WARN, detail + " (écart élevé)")

        run.step("Pointages", slews)

    def pulse_guide():
        if not info.can_pulse_guide:
            return SKIP, "pas de guidage par impulsions"
        rate_dec = info.guide_rate_dec_arcsec_per_s or 7.5
        rate_ra = info.guide_rate_ra_arcsec_per_s or rate_dec
        out, good = [], True
        for d, sign in ((GuideDirection.NORTH, 1), (GuideDirection.SOUTH, -1),
                        (GuideDirection.EAST, 1), (GuideDirection.WEST, -1)):
            a = mount.state().coordinates
            mount.pulse_guide(d, 2000)
            time.sleep(0.5)
            b = mount.state().coordinates
            if d in (GuideDirection.NORTH, GuideDirection.SOUTH):
                moved, expected = arcsec(b.dec_degrees - a.dec_degrees), 2 * rate_dec
            else:   # en secondes d'arc d'AD, comme la vitesse de guidage ASCOM
                moved, expected = ((b.ra_hours - a.ra_hours + 12) % 24 - 12) * 15 * 3600, 2 * rate_ra
            ratio = moved * sign / expected if expected else 0
            good &= 0.5 <= ratio <= 2.0
            out.append(f"{d.value} {moved:+.1f}\" (attendu {sign * expected:+.0f}\")")
        detail = "impulsions de 2 s : " + ", ".join(out)
        if good:
            return OK, detail
        return WARN, detail + (" -> sens ou amplitude inattendus ; certaines montures ne reportent pas"
                               " les impulsions dans leur position : à vérifier sur une étoile la nuit")

    run.step("Guidage par impulsions", pulse_guide)

    if info.can_move_axis and not args.skip_slew and run.confirm("Tester une rotation lente de l'axe Dec pendant 2 s ?"):
        def axis():
            a = mount.state().coordinates.dec_degrees
            try:
                mount.move_axis(Axis.SECONDARY, 0.5)
                time.sleep(2)
            finally:
                mount.move_axis(Axis.SECONDARY, 0.0)
            time.sleep(0.5)
            moved = mount.state().coordinates.dec_degrees - a
            return (OK if abs(moved) > 0.3 else WARN), f"déplacement Dec {moved:+.2f}° (attendu ≈ ±1°)"
        run.step("Rotation d'axe", axis)

    return mount


def finish_mount(run: Run, mount: Optional[Mount], args) -> None:
    if mount is None:
        return
    try:
        if mount.connected:
            info = mount.info()
            if info.can_park and not args.no_park and run.confirm("Parquer la monture pour finir ?"):
                run.step("Parcage", lambda: (OK, f"parquée : {mount.park(timeout_s=300).parked}"))
            elif info.can_set_tracking:
                mount.set_tracking(TrackingMode.STOPPED)
                run.say("Suivi arrêté (monture non parquée).")
    finally:
        for t in threading.enumerate():
            if isinstance(t, MountLogger):
                t.stop()
                run.say(f"monture.csv : {t.rows} lignes enregistrées, {t.errors} lectures en erreur")
        try:
            mount.disconnect()
        except DeviceError:
            pass


# ───────────────────────── Caméra ─────────────────────────

def camera_tests(run: Run, devs: Devices, args) -> None:
    cams = devs.list_devices(DeviceKind.CAMERA)
    if not cams:
        run.step("Caméra trouvée", lambda: (FAIL, "aucune caméra : ASCOM Remote est-il démarré avec la caméra ?"))
        return
    if len(cams) > 1:
        run.say(f"Plusieurs caméras, j'utilise la première : {[c.name for c in cams]}")
    cam = devs.camera(cams[0].id)
    images = run.dir / "images"
    ctx: dict = {}

    def connect():
        cam.connect()
        i = cam.info()
        ctx["info"] = i
        s = cam.status()
        temp = "?" if s.temperature_c is None else f"{s.temperature_c:.1f} °C"
        gain = f"gain {i.gain_min}-{i.gain_max}" if i.can_set_gain else "gain fixe"
        return OK, (f"{cams[0].name} : {i.width_px}x{i.height_px} px de {i.pixel_size_um_x} µm, {gain}, "
                    f"pose {i.exposure_min_s}-{i.exposure_max_s} s, binning max {i.max_bin_x}, capteur à {temp}")

    if run.step("Connexion caméra", connect) == FAIL:
        return
    info = ctx["info"]

    def stats(path: Path) -> tuple[str, bool]:
        data, _ = read_fits(path)
        d = data.astype(np.float64)
        saturated = float(np.mean(d >= info.max_adu * 0.98))
        text = f"moyenne {d.mean():.0f}, écart-type {d.std():.1f}, min {d.min():.0f}, max {d.max():.0f} ADU"
        return text, saturated > 0.5

    def first_exposure():
        exp = max(info.exposure_min_s, args.exposure)
        r = cam.expose(exp, images, "01_premiere_pose", extra_header={"COMMENT1": "test terrain"})
        text, sat = stats(r.fits_path)
        if (r.width_px, r.height_px) != (info.width_px, info.height_px):
            return FAIL, f"taille {r.width_px}x{r.height_px}, attendu {info.width_px}x{info.height_px}"
        return (WARN, text + " -> image saturée : trop de lumière ?") if sat else (OK, f"{r.fits_path.name} : {text}")

    run.step("Première pose", first_exposure)

    def series():
        exp = max(info.exposure_min_s, args.exposure)
        t0 = time.monotonic()
        n = 5
        for k in range(n):
            cam.expose(exp, images, f"02_serie_{k + 1}")
        per = (time.monotonic() - t0) / n
        return OK, (f"{n} poses de {exp} s : {per:.1f} s par image, soit {per - exp:.1f} s de lecture et "
                    f"téléchargement -> au mieux une correction de guidage toutes les {per:.1f} s")

    run.step("Série de 5 poses (cadence)", series)

    def binning():
        if info.max_bin_x < 2:
            return SKIP, "pas de binning"
        try:
            cam.configure(bin_x=2)
            r = cam.expose(max(info.exposure_min_s, args.exposure), images, "03_bin2")
        finally:
            cam.configure(bin_x=1)
        expected = (info.width_px // 2, info.height_px // 2)
        if (r.width_px, r.height_px) != expected:
            return WARN, f"taille {r.width_px}x{r.height_px}, attendu {expected[0]}x{expected[1]}"
        return OK, f"binning 2x2 : {r.width_px}x{r.height_px}"

    run.step("Binning 2x2", binning)

    def abort():
        if not info.can_abort:
            return SKIP, "la caméra ne sait pas interrompre une pose"
        threading.Timer(1.5, cam.abort).start()
        try:
            cam.expose(min(10.0, info.exposure_max_s), images, "04_interrompue")
        except OperationAborted:
            time.sleep(1)
            return OK, f"pose de 10 s interrompue, état ensuite : {cam.status().state}"
        return WARN, "la pose est allée au bout malgré l'interruption"

    run.step("Interruption d'une pose", abort)
    try:
        cam.disconnect()
    except DeviceError:
        pass


# ───────────────────────── Programme ─────────────────────────

def main() -> int:
    ap = argparse.ArgumentParser(description="Test terrain de la monture et de la caméra")
    ap.add_argument("--servers", nargs="*", help="serveurs Alpaca hôte:port (défaut : OmniSim et ASCOM Remote locaux)")
    ap.add_argument("--only", choices=["mount", "camera"], help="ne tester qu'un appareil")
    ap.add_argument("--out", default=".", help="dossier où créer terrain_<date>/")
    ap.add_argument("--exposure", type=float, default=1.0, help="durée des poses de test, en s (défaut 1)")
    ap.add_argument("--sun-margin", type=float, default=45.0, help="distance minimale au Soleil, en degrés (défaut 45)")
    ap.add_argument("--min-alt", type=float, default=25.0, help="hauteur minimale des cibles, en degrés (défaut 25)")
    ap.add_argument("--skip-slew", action="store_true", help="aucun pointage ni rotation d'axe")
    ap.add_argument("--no-park", action="store_true", help="ne pas parquer à la fin")
    ap.add_argument("--yes", action="store_true", help="répondre oui à toutes les questions (simulateur uniquement !)")
    args = ap.parse_args()

    out = Path(args.out) / f"terrain_{dt.datetime.now():%Y%m%d_%H%M%S}"
    run = Run(out, args.yes)
    run.say(f"Test terrain -> {out.resolve()}")
    mount = None
    devs = Devices(servers=args.servers or None)
    try:
        def discover():
            found = devs.list_devices()
            if devs.last_errors:
                run.say(f"   serveurs en erreur : {devs.last_errors}")
            if not found:
                return FAIL, "aucun appareil. Vérifier qu'ASCOM Remote (port 11111) ou OmniSim (32323) est démarré"
            return OK, ", ".join(f"{d.kind.name} {d.name} [{d.id}]" for d in found)

        if run.step("Recherche des appareils", discover) != FAIL:
            if args.only != "camera":
                mount = mount_tests(run, devs, args)
            if args.only != "mount":
                camera_tests(run, devs, args)
    except KeyboardInterrupt:
        run.say("!!! Interrompu (Ctrl+C) : arrêt des mouvements")
        if mount is not None:
            try:
                mount.stop_slew()
                mount.move_axis(Axis.SECONDARY, 0.0)
            except Exception:
                pass
    finally:
        finish_mount(run, mount, args)
        devs.close()
        run.write_report(f"Serveurs : {', '.join(args.servers or ['OmniSim / ASCOM Remote locaux'])}")
        run.say()
        run.say("Résumé :")
        for name, status, _, _ in run.results:
            run.say(f"   [{status}] {name}")
        run.say(f"Rapport : {(out / 'rapport.md').resolve()}")
        run.journal.close()
    return 1 if any(r[1] == FAIL for r in run.results) else 0


if __name__ == "__main__":
    sys.exit(main())
