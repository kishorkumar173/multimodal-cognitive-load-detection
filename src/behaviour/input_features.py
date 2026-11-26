import csv
import os
import time
import threading

from pynput import keyboard
from pynput import mouse


# ============================================================
# PATHS
# ============================================================

OUTPUT_DIR = "data/raw/test_behaviour"
OUTPUT_FILE = os.path.join(
    OUTPUT_DIR,
    "behaviour_events.csv"
)

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)


# ============================================================
# GLOBAL VARIABLES
# ============================================================

start_time = time.time()

running = True

lock = threading.Lock()

events = []


# ============================================================
# TIMESTAMP
# ============================================================

def get_timestamp():

    return time.time() - start_time


# ============================================================
# KEYBOARD CALLBACK
# ============================================================

def on_key_press(key):

    global running

    timestamp = get_timestamp()

    try:

        key_name = key.char

        # We DO NOT store the actual character.
        # This preserves privacy.

        if key_name is not None:

            key_type = "character"

        else:

            key_type = "unknown"

    except AttributeError:

        key_type = "special"

    # Identify correction keys
    if key == keyboard.Key.backspace:

        action = "backspace"

    elif key == keyboard.Key.enter:

        action = "enter"

    elif key == keyboard.Key.space:

        action = "space"

    else:

        action = "keypress"

    with lock:

        events.append([
            timestamp,
            "keyboard",
            action,
            key_type
        ])


# ============================================================
# KEYBOARD RELEASE
# ============================================================

def on_key_release(key):

    global running

    if key == keyboard.Key.esc:

        print("ESC detected.")
        running = False

        return False

    return True


# ============================================================
# MOUSE MOVE
# ============================================================

last_mouse_x = None
last_mouse_y = None

def on_move(x, y):

    global last_mouse_x
    global last_mouse_y

    timestamp = get_timestamp()

    if last_mouse_x is not None:

        dx = x - last_mouse_x
        dy = y - last_mouse_y

        distance = (
            (dx ** 2 + dy ** 2)
            ** 0.5
        )

    else:

        distance = 0.0

    last_mouse_x = x
    last_mouse_y = y

    with lock:

        events.append([
            timestamp,
            "mouse",
            "move",
            distance
        ])


# ============================================================
# MOUSE CLICK
# ============================================================

def on_click(x, y, button, pressed):

    if not pressed:
        return

    timestamp = get_timestamp()

    with lock:

        events.append([
            timestamp,
            "mouse",
            "click",
            str(button)
        ])


# ============================================================
# MOUSE SCROLL
# ============================================================

def on_scroll(x, y, dx, dy):

    timestamp = get_timestamp()

    with lock:

        events.append([
            timestamp,
            "mouse",
            "scroll",
            f"{dx},{dy}"
        ])


# ============================================================
# START LISTENERS
# ============================================================

keyboard_listener = keyboard.Listener(
    on_press=on_key_press,
    on_release=on_key_release
)

mouse_listener = mouse.Listener(
    on_move=on_move,
    on_click=on_click,
    on_scroll=on_scroll
)


print("=" * 60)
print("BEHAVIOURAL FEATURE COLLECTION")
print("=" * 60)

print()
print("Keyboard + mouse monitoring started.")
print()
print("IMPORTANT:")
print("- Actual typed characters are NOT stored.")
print("- Only behavioural statistics/events are stored.")
print()
print("Perform normal computer activity.")
print("Press ESC to stop.")
print("=" * 60)


keyboard_listener.start()
mouse_listener.start()


# ============================================================
# MAIN WAIT LOOP
# ============================================================

try:

    while running:

        time.sleep(0.1)

except KeyboardInterrupt:

    print()
    print("Ctrl+C detected.")

    running = False


# ============================================================
# STOP LISTENERS
# ============================================================

keyboard_listener.stop()
mouse_listener.stop()

keyboard_listener.join()
mouse_listener.join()


# ============================================================
# SAVE EVENTS
# ============================================================

print()
print("Saving behavioural data...")

with open(
    OUTPUT_FILE,
    "w",
    newline=""
) as csv_file:

    writer = csv.writer(csv_file)

    writer.writerow([
        "timestamp",
        "source",
        "action",
        "value"
    ])

    with lock:

        for event in events:

            writer.writerow(event)


# ============================================================
# SUMMARY
# ============================================================

keyboard_events = 0
mouse_events = 0

for event in events:

    if event[1] == "keyboard":

        keyboard_events += 1

    elif event[1] == "mouse":

        mouse_events += 1


print()
print("=" * 60)
print("BEHAVIOURAL COLLECTION COMPLETED")
print("=" * 60)

print(
    f"Total events    : {len(events)}"
)

print(
    f"Keyboard events : {keyboard_events}"
)

print(
    f"Mouse events    : {mouse_events}"
)

print(
    f"CSV saved to    : {OUTPUT_FILE}"
)

print("=" * 60)