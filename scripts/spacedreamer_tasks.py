"""Current experiment scope. The pinned upstream release still contains five tasks."""

import json

DEFAULT_BITS = {"stack_cups": 4, "zipper_pulling": 8, "plug_in_charger": 4}
RETIRED = {"tennis_ball_stopping_left_arm", "tennis_ball_stopping_right_arm"}


def active_inventory(path):
    """Read older inventories without rescheduling the discontinued recordings."""
    rows = json.loads(path.read_text())
    selected = [row for row in rows if row["task"] not in RETIRED]
    names = {row["task"] for row in selected}
    if not selected or not names <= DEFAULT_BITS.keys() or len(names) != len(selected):
        raise ValueError("Expected distinct, active SpaceDreamer tasks in inventory")
    return selected
