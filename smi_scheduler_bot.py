# file: smi_scheduler_bot.py
from __future__ import annotations

import base64
import io
import logging
import os
import sys
import time
from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np
from PIL import Image

import pytesseract
from pytesseract import TesseractNotFoundError

from selenium import webdriver
from selenium.webdriver.chrome.options import Options as ChromeOptions
from selenium.webdriver.chrome.service import Service as ChromeService
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait, Select
from selenium.webdriver.support import expected_conditions as EC
from selenium.common.exceptions import TimeoutException

# ---------- Config ----------

@dataclass
class BotConfig:
    login_url: str
    username: str
    password: str
    headless: bool = False
    timeout: int = 20
    tesseract_relpath: str = "Tesseract-OCR/tesseract.exe"
    # OCR tuning
    whitelist: str = "abcdefghijklmnopqrstuvwxyz"    # or "abcdefghijklmnopqrstuvwxyz0123456789"
    use_dicts: bool = True                            # False if captcha is random letters
    max_ocr_retries: int = 1                          # extra OCR attempts per captcha

# ---------- Utilities ----------

def get_local_tesseract_path(cfg: BotConfig) -> str:
    base = os.path.dirname(os.path.abspath(__file__))
    candidate = os.path.join(base, cfg.tesseract_relpath)
    return os.path.normpath(candidate)

def ensure_tesseract_available(cfg: BotConfig) -> None:
    path = get_local_tesseract_path(cfg)
    if not os.path.isfile(path):
        logging.error("Local tesseract not found at: %s", path)
        raise FileNotFoundError(
            f"Tesseract executable not found at {path}. Place tesseract.exe and tessdata/ in that folder."
        )
    pytesseract.pytesseract.tesseract_cmd = path
    try:
        ver = os.popen(f'"{path}" --version').read().strip().splitlines()[0]
        logging.info("Using local tesseract: %s", ver)
    except Exception:
        logging.info("Local tesseract path set to %s", path)

# ---------- WebDriver ----------

def create_chrome_driver(cfg: BotConfig) -> webdriver.Chrome:
    options = ChromeOptions()
    if cfg.headless:
        options.add_argument("--headless=new")
    options.add_argument("--no-sandbox")
    options.add_argument("--disable-dev-shm-usage")
    options.add_argument("--disable-gpu")
    options.add_argument("--window-size=1280,900")
    driver = webdriver.Chrome(service=ChromeService(), options=options)
    driver.set_page_load_timeout(60)
    return driver

# ---------- Captcha helpers ----------

def fetch_captcha_bytes(driver: webdriver.Chrome, captcha_id: str) -> bytes:
    """
    Fetch captcha image bytes. If captcha_id is a container, find its <img> child.
    Prefer base64 data URLs; otherwise fall back to element screenshot.
    """
    container = driver.find_element(By.ID, captcha_id)
    el = container
    if container.tag_name.lower() != "img":
        try:
            el = container.find_element(By.TAG_NAME, "img")
        except Exception:
            el = container

    src = el.get_attribute("src") or ""
    if src.startswith("data:image/"):
        b64 = src.split(",", 1)[1]
        return base64.b64decode(b64)
    if src:
        return el.screenshot_as_png
    return container.screenshot_as_png

def _as_gray(png_bytes: bytes) -> np.ndarray:
    arr = np.frombuffer(png_bytes, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError("Failed to decode captcha bytes")
    return img

def _pre_bin_resize(gray: np.ndarray) -> np.ndarray:
    gray = cv2.bilateralFilter(gray, 5, 50, 50)
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bw = cv2.resize(bw, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    return bw

def _pipe_noise_heavy(gray: np.ndarray) -> np.ndarray:
    bw = _pre_bin_resize(gray)
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    return bw

def _pipe_thin_text(gray: np.ndarray) -> np.ndarray:
    bw = _pre_bin_resize(gray)
    bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, np.ones((2, 2), np.uint8))
    return bw

def _ocr_with_conf(pil_img: Image.Image, config: str) -> tuple[str, float]:
    data = pytesseract.image_to_data(pil_img, config=config, output_type=pytesseract.Output.DICT)
    text = "".join(data.get("text", [])).strip()
    confs = data.get("conf", [])
    vals = []
    for c in confs:
        try:
            v = float(c)
            if v >= 0:
                vals.append(v)
        except Exception:
            pass
    mean_conf = float(np.mean(vals)) if vals else 0.0
    return text, mean_conf

def _ocr_candidates(gray: np.ndarray, cfg: BotConfig) -> list[tuple[str, float, str]]:
    candidates: list[tuple[str, float, str]] = []
    pipelines = (_pipe_noise_heavy, _pipe_thin_text)
    common = f"--oem 3 -c tessedit_char_whitelist={cfg.whitelist}"
    if not cfg.use_dicts:
        common += " -c load_system_dawg=0 -c load_freq_dawg=0"
    configs = [f"{common} --psm 7", f"{common} --psm 8"]
    for proc in pipelines:
        bw = proc(gray)
        pil = Image.fromarray(bw)
        for c in configs:
            txt, conf = _ocr_with_conf(pil, c)
            candidates.append((txt, conf, c))
    return candidates

def read_captcha_from_element(driver: webdriver.Chrome, cfg: BotConfig, captcha_id: str = "captchaImage") -> str:
    WebDriverWait(driver, cfg.timeout).until(EC.presence_of_element_located((By.ID, captcha_id)))
    best_text = ""
    best_conf = -1.0
    tries = cfg.max_ocr_retries + 1
    for attempt in range(1, tries + 1):
        raw = fetch_captcha_bytes(driver, captcha_id)
        gray = _as_gray(raw)
        try:
            candidates = _ocr_candidates(gray, cfg)
        except Exception as e:
            logging.exception("OCR pipeline failed: %s", e)
            continue
        cand = max(candidates, key=lambda x: (x[0] != "", x[1]))
        text, conf, used = cand
        logging.info("OCR attempt %d -> '%s' (conf=%.1f) [%s]", attempt, text, conf, used)
        if conf > best_conf:
            best_text, best_conf = text, conf
        if len(text) >= 4 and conf >= 70:
            break
    return best_text

# ---------- Page actions ----------

def find_and_fill_input(driver: webdriver.Chrome, cfg: BotConfig, by: By, locator: str, value: str) -> None:
    el = WebDriverWait(driver, cfg.timeout).until(EC.presence_of_element_located((by, locator)))
    el.clear()
    el.send_keys(value)

def login(driver: webdriver.Chrome, cfg: BotConfig) -> Tuple[bool, str]:
    """
    Fill username, password, solve captcha (OCR), paste into _cfield, click Ingresar,
    and verify login by checking for the JUAN MENENDEZ dropdown.
    Returns (submitted_bool, ocr_text)
    """
    # 1) Fill username / password
    logging.info("Filling username...")
    find_and_fill_input(driver, cfg, By.ID, "vUSERNAME", cfg.username)

    logging.info("Filling password...")
    find_and_fill_input(driver, cfg, By.ID, "vPASSWORD", cfg.password)

    # 2) OCR captcha
    logging.info("Reading captcha image with Tesseract...")
    ocr_text = read_captcha_from_element(driver, cfg, captcha_id="captchaImage")

    # 3) Paste into captcha input id="_cfield"
    logging.info("Filling captcha input _cfield with OCR text: '%s'", ocr_text)
    find_and_fill_input(driver, cfg, By.ID, "_cfield", ocr_text)

    # 4) Click the Ingresar button directly
    try:
        ingresar_btn = WebDriverWait(driver, cfg.timeout).until(
            EC.element_to_be_clickable((By.XPATH, "//input[@type='button' and @name='INGRESAR']"))
        )
        ingresar_btn.click()
        logging.info("Clicked the Ingresar button.")
    except TimeoutException:
        logging.error("Ingresar button not found.")
        return False, ocr_text

    # 5) Verify login by waiting for "JUAN MENENDEZ" anchor
    try:
        WebDriverWait(driver, cfg.timeout).until(
            EC.presence_of_element_located(
                (By.XPATH, "//a[contains(@class,'dropdown-toggle') and contains(text(),'JUAN MENENDEZ')]")
            )
        )
        logging.info("Login successful: 'JUAN MENENDEZ' found.")
        return True, ocr_text
    except TimeoutException:
        logging.warning("Login verification failed: 'JUAN MENENDEZ' not found.")
        return False, ocr_text
    

def navigate_to_schedule(driver: webdriver.Chrome, cfg: BotConfig) -> None:
    """
    Navigate from home to the schedule page:
    1. Click 'Reservas' in the menu
    2. Click 'Reservar hora'
    3. Select 'MEDICINA GENERAL' (value=648) in the dropdown vESP
    """

    # 1. Click 'Reservas' link
    try:
        reservas_link = WebDriverWait(driver, cfg.timeout).until(
            EC.element_to_be_clickable(
                (By.XPATH, "//a[contains(text(),'Reservas') and contains(@onclick,'wpaugreservas')]")
            )
        )
        reservas_link.click()
        logging.info("Clicked 'Reservas' menu link.")
    except TimeoutException:
        logging.error("Could not find 'Reservas' menu link.")
        return

    # 2. Click 'Reservar hora' box
    try:
        reservar_hora = WebDriverWait(driver, cfg.timeout).until(
            EC.element_to_be_clickable(
                (By.XPATH, "//a[contains(@href,'W0014E') and .//b[contains(text(),'Reservar hora')]]")
            )
        )
        reservar_hora.click()
        logging.info("Clicked 'Reservar hora' option.")
    except TimeoutException:
        logging.error("Could not find 'Reservar hora' option.")
        return

    # 3. Select 'MEDICINA GENERAL' in dropdown
    try:
        esp_select_el = WebDriverWait(driver, cfg.timeout).until(
            EC.presence_of_element_located((By.ID, "vESP"))
        )
        select = Select(esp_select_el)
        select.select_by_value("648")
        logging.info("Selected 'MEDICINA GENERAL' in specialty dropdown.")
    except TimeoutException:
        logging.error("Could not find specialty dropdown vESP.")
    except Exception as e:
        logging.exception("Failed selecting option in vESP dropdown: %s", e)

# ---------- Retry helpers ----------

def refresh_captcha(driver: webdriver.Chrome, cfg: BotConfig, captcha_id: str = "captchaImage") -> None:
    """
    Refresh the captcha by clicking the 'Recargar imagen' link.
    """
    try:
        recargar = WebDriverWait(driver, cfg.timeout).until(
            EC.element_to_be_clickable((By.XPATH, "//a[contains(text(),'Recargar imagen')]"))
        )
        recargar.click()
        logging.info("Clicked 'Recargar imagen' link to refresh captcha.")
        time.sleep(0.5)
        return
    except TimeoutException:
        logging.error("Could not find 'Recargar imagen' link to refresh captcha.")
    except Exception as e:
        logging.exception("Unexpected error refreshing captcha: %s", e)

    # Try common refresh selectors if present
    for sel in ["#refreshCaptcha", ".captcha-refresh", "button[title*='captcha']"]:
        try:
            btn = driver.find_element(By.CSS_SELECTOR, sel)
            btn.click()
            logging.info("Clicked captcha refresh button: %s", sel)
            time.sleep(0.5)
            return
        except Exception:
            continue

    # Fallback: reload page and re-enter username/password (captcha will be new)
    try:
        driver.get(cfg.login_url)
        WebDriverWait(driver, cfg.timeout).until(EC.presence_of_element_located((By.TAG_NAME, "body")))
        logging.info("Page reloaded to refresh captcha.")
    except Exception:
        logging.exception("Failed to reload page for captcha refresh.")

def attempt_login_with_retries(driver: webdriver.Chrome, cfg: BotConfig, attempts: int = 5) -> Tuple[bool, str]:
    """
    Try to login up to `attempts` times. Refresh captcha between attempts if needed.
    Returns (success, last_ocr_text).
    """
    last_ocr = ""
    for i in range(1, attempts + 1):
        logging.info("=== Login attempt %d/%d ===", i, attempts)
        success, ocr_text = login(driver, cfg)
        last_ocr = ocr_text
        if success:
            return True, ocr_text
        logging.info("Login attempt %d failed. Refreshing captcha and retrying...", i)
        refresh_captcha(driver, cfg, captcha_id="captchaImage")
    return False, last_ocr

# ---------- Orchestration / main ----------

def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")

    cfg = BotConfig(
        login_url="https://reservasweb.smi.com.uy/Autogestion/servlet/com.mgkwebfrontend.autogestion.wpauglogin",
        username="5088530",
        password="2001fafa",
        headless=False,
        timeout=10,
        tesseract_relpath="Tesseract-OCR/tesseract.exe",
        whitelist="abcdefghijklmnopqrstuvwxyz",
        use_dicts=True,
        max_ocr_retries=1,
    )

    # Ensure local tesseract exists and configure pytesseract
    try:
        ensure_tesseract_available(cfg)
    except FileNotFoundError as e:
        logging.error("%s", e)
        logging.error("Place Tesseract-OCR/tesseract.exe and the tessdata/ folder next to it.")
        sys.exit(1)

    driver = None
    try:
        driver = create_chrome_driver(cfg)
        logging.info("Opening login page: %s", cfg.login_url)
        driver.get(cfg.login_url)
        WebDriverWait(driver, cfg.timeout).until(EC.presence_of_element_located((By.TAG_NAME, "body")))
        logging.info("Login page loaded.")

        success, ocr_text = attempt_login_with_retries(driver, cfg, attempts=5)
        logging.info("Final OCR text from last attempt: '%s'", ocr_text)

        if success:
            logging.info("Logged in successfully within retry limit.")
            navigate_to_schedule(driver, cfg)
        else:
            logging.error("All login attempts failed. Leaving browser open for inspection.")
            try:
                input("Press Enter to close the browser and exit...")
            except Exception:
                pass

    except Exception as e:
        logging.exception("Fatal error: %s", e)
        try:
            input("An error occurred. Inspect the browser, then press Enter to close and exit...")
        except Exception:
            pass
    finally:
        if driver:
            try:
                driver.quit()
            except Exception:
                pass

if __name__ == "__main__":
    main()
