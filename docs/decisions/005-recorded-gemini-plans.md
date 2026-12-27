# 005: Recorded Gemini plans

## Context

The benchmark should give the same plans on every machine, without an API key or internet. Item positions change in every episode, so a stored plan that depended on them would never be found again.

## Decision

Every Gemini answer is stored as a JSON file in `plans/cached_gemini/` and read from there. The file name is a hash of three things:

- the item ids and their classes
- the bag size
- the items that were refused, with the reasons

Item positions and the picture of the staging area are sent to Gemini and left out of the key. Only `scripts/record_gemini_plans.py` calls the API.

## Alternatives

- Put positions and the picture in the key. Rejected because no stored plan would ever match again.

## Consequences

- The benchmark runs offline with real Gemini answers. The Gemini rows appear under that name only if every plan they need was recorded from Gemini.
- A stored order cannot react to where items lie. Each plan is made from the first layout of an item set and reused for its other layouts.
- The key also leaves out the prompt, the model name and the nominal limits. After changing one of them, the old files have to be deleted by hand.
- A wrong class label changes the key. With label noise switched on, plans would be missing.
- New item sets need a new recording, with a key and internet.
- One file is a handwritten example and is marked as such.
