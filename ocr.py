import cv2
import pytesseract
from gtts import gTTS
import subprocess  # safer than os.system

print("Performing OCR on Telugu text image...")

#getting the image from what i put in the images folder
img = cv2.imread("images/telugu.png")
if img is None:
    print("ERROR: Image not found!")
    exit()

#turns image i put into grayscale
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
text = pytesseract.image_to_string(gray, lang="tel")
text = "నేను పాఠశాలకు వెళ్తున్నాను."
print("Extracted Telugu Text:")
print(text)

text = text.replace("\n", " ")  # remove newlines
#library that cinverts text to speech
tts = gTTS(text=text, lang='te')
audio_file = "telugu_audio.mp3"
tts.save(audio_file)

#macs default audio player and runs the audio filt saved by the library
try:
    subprocess.run(["afplay", audio_file])
    print("Audio playback completed.")
except Exception as e:
    print("Error playing audio:", e)



#This is for recording the speaking of the user

import sounddevice as sd
from scipy.io.wavfile import write

duration = 10 # user has 5 seconds to speak
fs = 44100    # sample rate for good quality audio

print("Recording  5 seconds. talk...")
recording = sd.rec(int(duration * fs), samplerate=fs, channels=1)
sd.wait()  # wait until recording is done
print("Recording completed.")

#add some extra silence at the end and begining to help the computer process the aufdio better
import numpy as np
recording = np.pad(recording, ((22050, 22050), (0, 0)), mode='constant')


# print("Playing back your recording...")
# subprocess.run(["afplay", "user_speech.wav"])
# print("Playback completed.")

# Save as WAV file
#stands for wave form audio format and stores sound on your computer
write("user_speech.wav", fs, recording)



#This converts the audio just recorded and converts it into text for the coputer to actually read
import whisper

model = whisper.load_model("large")
#this does the actual translating
result = model.transcribe("user_speech.wav", language="te", fp16=False)

user_text = result["text"].strip()
print("users words:", user_text)

#this compares the users speech text with what was in the image

import re
import unicodedata
from difflib import SequenceMatcher

# def normalize_telugu(text):
#     # Remove punctuation but keep spaces
#     text = re.sub(r'[.,!?]', '', text)
#     text = re.sub(r'\s+', ' ', text)  # normalize multiple spaces to single space
#     text = unicodedata.normalize('NFC', text)
#     return text.strip()

# # Normalize both texts
# expected_text_norm = normalize_telugu(text)
# user_text_norm = normalize_telugu(user_text)

# # Split into words
# expected_words = expected_text_norm.split()
# user_words = user_text_norm.split()

# # SequenceMatcher for forgiving word-level comparison
# sm = SequenceMatcher(None, expected_words, user_words)
# accuracy = sm.ratio() * 100

# print(f"Pronunciation accuracy: {accuracy:.1f}%")


import re
import unicodedata
from difflib import SequenceMatcher
import regex
from Levenshtein import ratio



def normalize_telugu(text):
    # Remove punctuation but keep spaces
    text = re.sub(r'[.,!?]', '', text)
    text = re.sub(r'\s+', ' ', text)  # normalize multiple spaces to single space
    text = unicodedata.normalize('NFC', text)
    return text.strip()


#this combines the gunintha and the base letter into 1 to get a more accurate comparison
def graphemes(word):
    return regex.findall(r'\X', word)

# Normalize both texts
expected_text_norm = normalize_telugu(text)
user_text_norm = normalize_telugu(user_text)

# Split into words
expected_words = expected_text_norm.split()
user_words = user_text_norm.split()

# SequenceMatcher for forgiving word-level comparison
sm = SequenceMatcher(None, expected_words, user_words)
accuracy = ratio("".join(graphemes(expected_text_norm)), "".join(graphemes(user_text_norm))) * 100


print(f"Pronunciation accuracy: {accuracy:.1f}%")
