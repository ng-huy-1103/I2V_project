
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)

_RULES_PATH = Path(__file__).resolve().parent.parent / "configs" / "design_rules.json"
_rules_cache: Optional[Dict] = None


def _load_rules() -> Dict:
    """Load and cache design rules."""
    global _rules_cache
    if _rules_cache is None:
        with open(_RULES_PATH, "r", encoding="utf-8") as f:
            _rules_cache = json.load(f)
        logger.info("[prompt_builder] Loaded design rules from %s", _RULES_PATH)
    return _rules_cache


def get_room_types() -> List[str]:
    """Return available room types."""
    rules = _load_rules()
    return list(rules["room_types"].keys())


def get_styles() -> List[str]:
    """Return available design styles."""
    rules = _load_rules()
    return list(rules["design_styles"].keys())


def build_prompt(
    room_type: str = "living_room",
    style: str = "modern_minimalist",
    custom_details: str = "",
) -> str:

    rules = _load_rules()

    # Get room config
    room = rules["room_types"].get(room_type)
    if room is None:
        available = ", ".join(rules["room_types"].keys())
        raise ValueError(f"Unknown room_type '{room_type}'. Available: {available}")

    # Get style config
    style_cfg = rules["design_styles"].get(style)
    if style_cfg is None:
        available = ", ".join(rules["design_styles"].keys())
        raise ValueError(f"Unknown style '{style}'. Available: {available}")

    # 1. Style + room header
    # Use first prompt keyword only (e.g. "Bauhaus-inspired") — saves tokens
    style_short = style_cfg["prompt_keywords"].split(",")[0].strip()
    room_name = room_type.replace("_", " ")

    #  2. Scene description (spatial layout as photo caption) 
    scene = room["scene_description"]

    # 3. Color/characteristic hint 
  
    color_hint = style_cfg["colors"].split(",")[0].strip()

    # 4. Compose prompt 
 
    article = "an" if style_short[0].lower() in "aeiou" else "a"
    prompt = (
        f"professional interior photograph of {article} {style_short} {room_name}, "
        f"{scene}, {color_hint}"
    )

    if custom_details:
        prompt += f", {custom_details}"

    word_count = len(prompt.split())
    if word_count > 45:
        logger.warning(
            "[prompt_builder] Prompt may exceed 77 tokens (%d words). "
            "Trimming color hint.", word_count,
        )
        # Fallback: drop color hint
        prompt = (
            f"professional interior photograph of {article} {style_short} {room_name}, "
            f"{scene}"
        )
        if custom_details:
            prompt += f", {custom_details}"
        word_count = len(prompt.split())

    logger.info("[prompt_builder] Room: %s | Style: %s | ~%d words", room_type, style, word_count)
    logger.info("[prompt_builder] Prompt: %s", prompt)

    return prompt


def get_negative_prompt() -> str:
    """Return the design-aware negative prompt."""
    rules = _load_rules()
    neg = rules["negative_prompt_rules"]
    return f"{neg['always_exclude']}, {neg['interior_exclude']}"


#  CLI test  

if __name__ == "__main__":
    import sys
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    room = sys.argv[1] if len(sys.argv) > 1 else "living_room"
    style = sys.argv[2] if len(sys.argv) > 2 else "bauhaus"

    print(f"\n=== Room: {room} | Style: {style} ===\n")
    prompt = build_prompt(room_type=room, style=style)
    neg = get_negative_prompt()

    print(f"PROMPT:\n  {prompt}\n")
    print(f"NEGATIVE:\n  {neg}\n")

    print("=== Available room types ===")
    for r in get_room_types():
        print(f"  - {r}")

    print("\n=== Available styles ===")
    for s in get_styles():
        print(f"  - {s}")
