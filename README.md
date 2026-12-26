# Blink
A screen fade that cues you to blink. It works for me. Help me find out whether it works for you!

## What happens
| Days of use | What you see |
|---|---|
| 1 | Nothing. It only measures your normal blinking as a baseline. |
| 2 onward | A 2-second fade to black on every screen, once a minute, plus a 10-second fade every 45-60 minutes. |
| 7 | A popup with your results and a few questions. Copy it and send it to me. |

A day counts once the app has run for about 30 minutes. The popup appears after about an hour of use on day 7.

## Run
```bash
uv python pin 3.12
uv run src/blinkpublic/blink.py
```

Open http://127.0.0.1:4759 and check that the preview shows your face. If it doesn't, try `--cam 1`.
Keep it running while you work, and start it again after a PC restart. 
**for the first couple days in, it may be benifical to consciously blink twice when a trigger is seen, this can enforce the subconscious habit later, which makes it less distracting**

## Data privacy
Everything stays on your computer + Video isn't saved, and nothing is sent automatically. You see the whole summary before you send it.

## Problems
Windows is the main target; macOS and Linux are not tested but *fingers crossed* should work.
