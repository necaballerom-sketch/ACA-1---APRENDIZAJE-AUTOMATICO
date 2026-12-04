"""
Lanza la aplicación Streamlit localmente, valida su funcionamiento en vivo,
captura pantallas en alta resolución y graba DOS clips en 1920x1080
(100% sincronizados, esperando a que Streamlit termine cada ejecución para evitar
pantallas atenuadas o pestañas vacías):
  - video/clips/demo_part1_simulador.webm (Paola: Simulador en vivo rojo -> verde)
  - video/clips/demo_part2_tabs.webm      (Nicols: Comparativa & ROI + Explorador de Casos Reales)
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright


def wait_for_streamlit(url: str, timeout: int = 45) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen(url, timeout=2) as r:
                if r.status == 200:
                    return
        except Exception:
            time.sleep(0.5)
    raise RuntimeError(f"Streamlit no respondió en {url} dentro de {timeout}s")


def wait_streamlit_idle(page, extra_ms: int = 1200) -> None:
    """Espera a que desaparezca el indicador de ejecución ('Running/Stop') y la opacidad sea 1."""
    page.wait_for_timeout(400)
    try:
        page.wait_for_function(
            """() => {
                const status = document.querySelector('[data-testid="stStatusWidget"]');
                if (status && status.innerText && status.innerText.trim().length > 0) return false;
                const stale = document.querySelectorAll('[data-stale="true"]');
                return stale.length === 0;
            }""",
            timeout=25000,
        )
    except Exception:
        pass
    page.wait_for_timeout(extra_ms)


def scroll_to_top(page) -> None:
    page.evaluate(
        """() => {
            window.scrollTo(0, 0);
            for (const sel of ['section.stMain', 'section.main', '[data-testid="stAppViewContainer"]', '.main']) {
                const el = document.querySelector(sel);
                if (el) el.scrollTop = 0;
            }
        }"""
    )


def scroll_to_text(page, text: str) -> None:
    page.evaluate(
        """(t) => {
            const els = Array.from(document.querySelectorAll('h1,h2,h3,h4,p,div'));
            const hit = els.find(e => e.children.length === 0 && e.textContent && e.textContent.includes(t));
            if (hit) hit.scrollIntoView({behavior: 'smooth', block: 'start'});
        }""",
        text,
    )


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--part2-only", action="store_true")
    args = parser.parse_args()

    base_dir = Path(__file__).resolve().parents[1]
    py = sys.executable
    port = 8512
    url = f"http://127.0.0.1:{port}"

    clips_dir = base_dir / "video" / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)

    proc = subprocess.Popen(
        [
            py,
            "-m",
            "streamlit",
            "run",
            str(base_dir / "app.py"),
            "--server.port",
            str(port),
            "--server.address",
            "127.0.0.1",
            "--server.headless",
            "true",
            "--browser.gatherUsageStats",
            "false",
        ],
        cwd=str(base_dir),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    try:
        wait_for_streamlit(url)
        time.sleep(2.5)

        with sync_playwright() as p:
            browser = p.chromium.launch(channel="chrome", headless=True)

            # Calentar caché de modelos en Streamlit antes de grabar
            warm_ctx = browser.new_context(viewport={"width": 1920, "height": 1080})
            wpage = warm_ctx.new_page()
            wpage.goto(url, wait_until="networkidle")
            wpage.wait_for_selector("text=Resultado de Inferencia Comparativa", timeout=30000)
            wait_streamlit_idle(wpage, 1000)
            warm_ctx.close()

            # =================================================================
            # CLIP 1 (Paola): Simulador en vivo (Alerta Roja -> Cambio -> Verde)
            # =================================================================
            if not args.part2_only:
                rec1 = Path(tempfile.mkdtemp(prefix="aca1_rec1_"))

                ctx1 = browser.new_context(
                    viewport={"width": 1920, "height": 1080},
                    record_video_dir=str(rec1),
                    record_video_size={"width": 1920, "height": 1080},
                )
                p1 = ctx1.new_page()
                p1.goto(url, wait_until="networkidle")
                p1.wait_for_selector("text=Resultado de Inferencia Comparativa", timeout=30000)
                wait_streamlit_idle(p1, 1500)

                # Mostrar vista inicial con controles y bajar al veredicto ROJO (96.4% / 96.8%)
                p1.wait_for_timeout(1500)
                scroll_to_text(p1, "Resultado de Inferencia Comparativa")
                p1.wait_for_timeout(7500)

                # Cambiar escenario en sidebar a Entrega Óptima y esperar recálculo completo (sin atenuación)
                sidebar_box = p1.locator('[data-testid="stSidebar"] [data-testid="stSelectbox"]').first
                sidebar_box.click()
                p1.wait_for_timeout(800)
                p1.get_by_text("Entrega Óptima (A tiempo, mismo estado)", exact=True).click()
                p1.wait_for_selector("text=RIESGO BAJO", timeout=25000)
                wait_streamlit_idle(p1, 1200)

                # Asegurar scroll limpio en el veredicto VERDE y sostener
                scroll_to_text(p1, "Resultado de Inferencia Comparativa")
                p1.wait_for_timeout(7000)

                vid1_path = p1.video.path()
                ctx1.close()
                dst1 = clips_dir / "demo_part1_simulador.webm"
                shutil.move(vid1_path, dst1)
                shutil.rmtree(rec1, ignore_errors=True)
                print(f"Clip 1 guardado: {dst1} ({dst1.stat().st_size:,} bytes)")

            # =================================================================
            # CLIP 2 (Nicols): Tab 2 Comparativa & ROI + Tab 3 Explorador Casos
            # =================================================================
            rec2 = Path(tempfile.mkdtemp(prefix="aca1_rec2_"))

            ctx2 = browser.new_context(
                viewport={"width": 1920, "height": 1080},
                record_video_dir=str(rec2),
                record_video_size={"width": 1920, "height": 1080},
            )
            p2 = ctx2.new_page()
            p2.goto(url, wait_until="networkidle")
            p2.wait_for_selector("text=Resultado de Inferencia Comparativa", timeout=30000)
            wait_streamlit_idle(p2, 2000)

            # Abrir Tab 2 (Comparativa de Modelos & ROI) y verificar activación real
            tab2 = p2.get_by_role("tab", name="📈 Comparativa de Modelos & ROI")
            tab2.click()
            p2.wait_for_selector("text=Tabla Comparativa Completa", state="visible", timeout=25000)
            wait_streamlit_idle(p2, 2000)
            p2.screenshot(path=str(clips_dir / "verify_tab2.png"))

            # Mostrar KPIs + Tabla + Curvas ROC/PR nítidas
            p2.wait_for_timeout(2500)
            scroll_to_text(p2, "Curva ROC Comparativa")
            p2.wait_for_timeout(4500)

            # Mostrar Simulador de Retorno Económico CRM
            scroll_to_text(p2, "Simulador de Retorno Económico CRM")
            p2.wait_for_timeout(4500)

            # Volver arriba y abrir Tab 3 (Explorador de Casos Reales) esperando contenido visible
            scroll_to_top(p2)
            p2.wait_for_timeout(800)
            tab3 = p2.get_by_role("tab", name="🔎 Explorador de Casos Reales (Test)")
            tab3.click()
            p2.wait_for_selector("text=Review Score Real", state="visible", timeout=25000)
            p2.wait_for_selector("text=ID del pedido:", state="visible", timeout=25000)
            wait_streamlit_idle(p2, 2000)

            # Filtrar a "Insatisfechos reales (Score 1-3)" y esperar a que termine el recálculo completo
            p2.get_by_text("Insatisfechos reales (Score 1-3)", exact=True).click()
            wait_streamlit_idle(p2, 2500)
            p2.wait_for_selector("text=Review Score Real", state="visible", timeout=20000)
            p2.screenshot(path=str(clips_dir / "verify_tab3.png"))
            p2.wait_for_timeout(5500)

            vid2_path = p2.video.path()
            ctx2.close()
            dst2 = clips_dir / "demo_part2_tabs.webm"
            shutil.move(vid2_path, dst2)
            shutil.rmtree(rec2, ignore_errors=True)
            print(f"Clip 2 guardado: {dst2} ({dst2.stat().st_size:,} bytes)")

            browser.close()

    finally:
        proc.terminate()
        try:
            proc.wait(timeout=8)
        except Exception:
            proc.kill()


if __name__ == "__main__":
    main()
