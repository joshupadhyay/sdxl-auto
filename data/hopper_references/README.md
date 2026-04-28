# Reference Hopper paintings for the LLM judge

The Tier 2 judge optionally seeds itself with authentic Edward Hopper paintings
to anchor its visual style judgments. Drop reference images in this directory.

## Recommended set (8 paintings)

These cover the breadth of Hopper's mature work — different motifs, palettes,
times of day:

- `nighthawks.jpg` — late-night diner, 1942
- `automat.jpg` — solitary woman at a coffee table, 1927
- `morning_sun.jpg` — woman on bed in morning light, 1952
- `office_at_night.jpg` — office workers under harsh light, 1940
- `gas.jpg` — isolated gas station at dusk, 1940
- `early_sunday_morning.jpg` — empty city street, 1930
- `house_by_the_railroad.jpg` — Victorian house beside tracks, 1925
- `rooms_by_the_sea.jpg` — interior with sea view, 1951

## Where to source them

Most of Hopper's works are still under copyright (he died 1967, US copyright
extends 70 years), but low-resolution reproductions for educational / evaluation
purposes generally fall under fair use. Good sources:

- Wikipedia / Wikimedia Commons (varies by work)
- The Whitney Museum collection (whitney.org)
- The Edward Hopper House Museum (edwardhopperhouse.org)
- Web Gallery of Art (wga.hu)

## File format

- `.png` or `.jpg` accepted
- Aim for 768–1536 px on the longest side (the judge resizes for vision input
  anyway; smaller is fine and reduces token cost)
- 8 images is the cap (`harness/judge.py:MAX_REFERENCES`); the judge uses the
  first 8 alphabetically

## How to disable

Pass `include_references=False` to `judge_image()` to skip references entirely.
The judge falls back to its system-prompt textual description of Hopper's style.
