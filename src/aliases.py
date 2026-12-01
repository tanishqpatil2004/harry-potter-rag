"""Deterministic Wizarding World alias & lore entity expansion."""

from __future__ import annotations

import re

# Bidirectional alias groups: if any term matches the query, add its canonical equivalents
# for BM25 lexical recall and query expansion without overwriting the user's original intent.
ALIAS_GROUPS: list[tuple[str, ...]] = [
    ("voldemort", "tom riddle", "tom marvolo riddle", "you-know-who", "he-who-must-not-be-named", "dark lord"),
    ("sirius black", "padfoot", "snuffles"),
    ("remus lupin", "moony", "professor lupin"),
    ("peter pettigrew", "wormtail", "scabbers"),
    ("james potter", "prongs"),
    ("severus snape", "half-blood prince", "snape"),
    ("albus dumbledore", "dumbledore"),
    ("barty crouch jr", "bartemius crouch", "mad-eye moody", "moody"),
    ("nymphadora tonks", "tonks"),
    ("rubeus hagrid", "hagrid"),
    ("dobby", "house-elf"),
    ("kreacher", "house-elf"),
    ("elder wand", "deathstick", "wand of destiny", "deathly hallows"),
    ("invisibility cloak", "deathly hallows"),
    ("resurrection stone", "gaunt ring", "marvolo's ring", "deathly hallows"),
    ("salazar slytherin's locket", "slytherin's locket", "r.a.b.", "regulus black", "horcrux"),
    ("tom riddle's diary", "riddle's diary", "horcrux"),
    ("rowena ravenclaw's diadem", "lost diadem", "grey lady", "gray lady", "helena ravenclaw"),
    ("helga hufflepuff's cup", "hufflepuff's cup", "gringotts"),
    ("sorcerer's stone", "philosopher's stone", "nicholas flamel"),
    ("room of requirement", "come and go room"),
    ("vanishing cabinet", "borgin and burkes"),
    ("marauder's map", "moony, wormtail, padfoot, and prongs"),
    ("dumbledore's army", "d.a."),
    ("order of the phoenix", "grimmauld place"),
    ("delphi", "delphini", "augurey", "cursed child"),
    ("albus severus potter", "albus potter"),
    ("scorpius malfoy", "scorpius"),
]


def expand_aliases_deterministic(query: str) -> list[str]:
    """Return canonical Wizarding World alias expansions matched in the query."""
    q_lower = query.lower()
    extras: list[str] = []
    seen: set[str] = set()
    for group in ALIAS_GROUPS:
        matched = any(re.search(rf"(?<!\w){re.escape(term)}(?!\w)", q_lower) for term in group)
        if matched:
            for term in group:
                if term not in q_lower and term not in seen:
                    seen.add(term)
                    extras.append(term)
    return extras[:8]
