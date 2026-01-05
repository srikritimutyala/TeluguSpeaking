import cv2
import pytesseract
from gtts import gTTS
import subprocess  # safer than os.system

print("Performing OCR on Telugu text image...")

# --- Step 1: OCR Telugu ---
img = cv2.imread("images/telugu.png")
if img is None:
    print("ERROR: Image not found!")
    exit()

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
text = pytesseract.image_to_string(gray, lang="tel")

print("Extracted Telugu Text:")
print(text)

# --- Step 2: Convert text to speech ---
text = text.replace("\n", " ")  # remove newlines

tts = gTTS(text=text, lang='te')
audio_file = "telugu_audio.mp3"
tts.save(audio_file)
print(f"Audio saved as {audio_file}")

# --- Step 3: Play audio using Mac afplay ---
try:
    subprocess.run(["afplay", audio_file])
    print("Audio playback completed.")
except Exception as e:
    print("Error playing audio:", e)
