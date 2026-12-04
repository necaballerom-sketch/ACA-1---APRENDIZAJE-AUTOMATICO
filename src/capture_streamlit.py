"""
Lanza la aplicación Streamlit localmente, valida su funcionamiento en vivo,
captura pantallas en alta resolución para el Póster PDF y graba una demostración
interactiva real en 1920x1080 para el Video de Sustentación.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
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
    base_dir = Path(__file__).resolve().parents[1]
    py = sys.executable
    port = 8511
    url = f"http://127.0.0.1:{port}"

    shots_dir = base_dir / "outputs" / "screenshots"
    clips_dir = base_dir / "video" / "clips"
    shots_dir.mkdir(parents=True, exist_ok=True)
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
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )

    try:
        wait_for_streamlit(url)
        time.sleep(2.0)

        with sync_playwright() as p:
            browser = p.chromium.launch(channel="chrome", headless=True)

            # 1) Capturas limpias para el póster (1440x900)
            ctx_shot = browser.new_context(viewport={"width": 1440, "height": 960}, device_scale_factor=2)
            page = ctx_shot.new_page()
            page.goto(url, wait_until="networkidle")
            page.wait_for_selector("text=Monitor Predictivo de Insatisfacción", timeout=30000)
            page.wait_for_timeout(2500)

            # Scroll al resultado de inferencia en vivo para la captura del simulador
            page.evaluate(
                """() => {
                    const el = Array.from(document.querySelectorAll('h3')).find(e => e.textContent.includes('Resultado de Inferencia'));
                    if (el) el.scrollIntoView({behavior: 'instant', block: 'start'});
                }"""
            )
            page.wait_for_timeout(1200)
            page.screenshot(path=str(shots_dir / "streamlit_simulador_alto_riesgo.png"))

            # Captura superior (Hero + controles)
            scroll_to_top(page)
            page.wait_for_timeout(800)
            page.screenshot(path=str(shots_dir / "streamlit_hero_controles.png"))

            # Captura Tab 2 (Comparativa de Modelos & ROI)
            page.get_by_role("tab", name="📈 Comparativa de Modelos & ROI").click()
            page.wait_for_timeout(2500)
            page.screenshot(path=str(shots_dir / "streamlit_comparativa.png"))
            ctx_shot.close()

            # 2) Grabación de demostración en vivo (1920x1080)
            rec_tmp = clips_dir / "raw_rec"
            if rec_tmp.exists():
                shutil.rmtree(rec_tmp)
            rec_tmp.mkdir(parents=True, exist_ok=True)

            ctx_vid = browser.new_context(
                viewport={"width": 1920, "height": 1080},
                record_video_dir=str(rec_tmp),
                record_video_size={"width": 1920, "height": 1080},
            )
            vpage = ctx_vid.new_page()
            vpage.goto(url, wait_until="networkidle")
            vpage.wait_for_selector("text=Monitor Predictivo de Insatisfacción", timeout=30000)
            vpage.wait_for_timeout(3500)

            # Bajar a mostrar los resultados del escenario Retraso Logístico Crítico (+9 días)
            scroll_to_text(vpage, "Resultado de Inferencia Comparativa")
            vpage.wait_for_timeout(7500)

            # Cambiar escenario en sidebar a "Entrega Óptima" para demostrar recálculo instantáneo en vivo
            sidebar_box = vpage.locator('[data-testid="stSidebar"] [data-testid="stSelectbox"]').first
            sidebar_box.click()
            vpage.wait_for_timeout(1200)
            vpage.get_by_text("Entrega Óptima (A tiempo, mismo estado)", exact=True).click()
            vpage.wait_for_timeout(2600)

            # Mostrar el veredicto VERDE (Riesgo Bajo) recalculado por los 3 modelos
            scroll_to_text(vpage, "Resultado de Inferencia Comparativa")
            vpage.wait_for_timeout(7500)

            # Volver arriba y abrir pestaña Comparativa de Modelos & ROI
            scroll_to_top(vpage)
            vpage.wait_for_timeout(1200)
            vpage.get_by_role("tab", name="📈 Comparativa de Modelos & ROI").click()
            vpage.wait_for_timeout(4500)
            scroll_to_text(vpage, "Curva ROC Comparativa")
            vpage.wait_for_timeout(5000)
            scroll_to_text(vpage, "Simulador de Retorno Económico CRM")
            vpage.wait_for_timeout(5000)

            # Abrir pestaña Explorador de Casos Reales (Test Set)
            scroll_to_top(vpage)
            vpage.wait_for_timeout(1000)
            vpage.get_by_role("tab", name="🔎 Explorador de Casos Reales (Test)").click()
            vpage.wait_for_timeout(5500)

            video_path = vpage.video.path()
            ctx_vid.close()
            browser.close()

            dst_video = clips_dir / "streamlit_live_demo.webm"
            shutil.move(video_path, dst_video)
            shutil.rmtree(rec_tmp, ignore_errors=True)
            print(f"Screenshots guardados en: {shots_dir}")
            print(f"Video en vivo guardado en: {dst_video} ({dst_video.stat().st_size:,} bytes)")

    finally:
        proc.terminate()
        try:
            proc.wait(timeout=8)
        except Exception:
            proc.kill()


if __name__ == "__main__":
    main()
