"""Pick the engine profile for a message, so the user never has to choose Balanced / Turbo / Vision by hand.

On the 32 GB Mac the three abilities compete for the same memory, so "adaptive" means switching the engine behind the
scenes. A switch costs a 2-3 s reload, and the conversation so far must then be read again (~400-540 tokens/s), so
the rule is: switch when the message needs it, or when it is cheap and clearly faster; otherwise stay.

- images in the message           -> vision   (required: only Vision can see images)
- Ultra mode or Max effort        -> balanced (required: needs 5 slots)
- a chat that holds images        -> vision   (optional: stays, or returns while the chat is short)
- Work (solo) message             -> turbo    (optional: ~50 tok/s on code/math vs ~37), only while the chat is short
- Chat (quick) message            -> stay     (Turbo is slower on Chinese prose, but a reload costs as much as it saves)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

# Optional switches only while re-reading the chat stays short (8K tokens ~ 15-20 s at worst).
CHEAP_SWITCH_TOKENS = 8000


@dataclass(frozen=True)
class ProfileChoice:
    target: str
    required: bool
    reason: str


def choose_profile(current: str, *, mode: str, effort: Optional[str], has_images: bool,
                   session_has_images: bool, prompt_tokens: Optional[int]) -> ProfileChoice:
    tokens = int(prompt_tokens or 0)
    if has_images:
        return ProfileChoice("vision", True, "images need Vision")
    if mode == "ultra" or effort == "max":
        return ProfileChoice("balanced", True, "Ultra / Max need 5 slots")
    if session_has_images:
        # Follow-ups about pasted images: stay in Vision, or go back while re-reading is cheap; past that the
        # images reach the model as text notes rather than paying a long re-read.
        if current == "vision" or tokens <= CHEAP_SWITCH_TOKENS:
            return ProfileChoice("vision", False, "this chat holds images")
        return ProfileChoice(current, False, "long chat: switching would re-read it")
    if mode == "solo":
        if current == "turbo":
            return ProfileChoice("turbo", False, "already fastest for solo work")
        if tokens <= CHEAP_SWITCH_TOKENS:
            return ProfileChoice("turbo", False, "solo work runs fastest in Turbo")
        return ProfileChoice(current, False, "long chat: switching would re-read it")
    return ProfileChoice(current, False, "chat stays where it is")
