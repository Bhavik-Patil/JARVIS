from __future__ import annotations

import re
from typing import Literal

Language = Literal["en", "hi", "mr", "auto"]

HINDI_CHARS = set("अआइईउऊऋएऐओऔकखगघङचछजझञटठडढणतथदधनपफबभमयरलवशषसहळक़ख़ग़ज़ड़ढ़य़ॐँाीुेोग्रक्षत्थद्धन्धप्धभ्बघ्धज्ञञ्च्छट्ठड्ढण्णत्थद्धन्धप्लब्धर्षश्लस्थिष्ठ्")

ENGLISH_RE = re.compile(r"[a-zA-Z]")

MARATHI_CHARS = set("क्किंकुँकूकेकोगो़गंगःगढ़गेनकरकेकोगोगागोगहाहिेलेंलोलालळेवेवोशशषस्थस्बस्मस्सहहालाळेवंवंवल्लवंश्चश्रष्टेहे")

def detect_language(text: str) -> str:
    hi_score = len([c for c in text if c in HINDI_CHARS])
    mr_score = len([c for c in text if c in MARATHI_CHARS])
    en_score = len(ENGLISH_RE.findall(text))

    if hi_score > en_score and hi_score > mr_score:
        return "hi"
    if mr_score > en_score and mr_score > hi_score:
        return "mr"
    if en_score >= hi_score and en_score >= mr_score:
        return "en"
    return "en"

class LanguageManager:
    def __init__(self, default: str = "auto", voice_enabled: bool = True):
        self.default = default if default in ("en", "hi", "mr") else "en"
        self.current = self.default
        self.auto_detect = (default == "auto")
        self.voice_enabled = voice_enabled

    @property
    def current_language(self) -> str:
        return self.current

    def set_language(self, lang: str) -> str:
        if lang in ("en", "hi", "mr"):
            self.current = lang
            self.auto_detect = False
        elif lang == "auto":
            self.auto_detect = True
        return self.current

    def set_voice_enabled(self, enabled: bool) -> None:
        self.voice_enabled = enabled

    def detect_and_set(self, text: str) -> str:
        detected = detect_language(text)
        self.current = detected
        return detected

    def get_voice_lang(self) -> str:
        return self.current