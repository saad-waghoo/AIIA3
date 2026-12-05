# Qualitative examples (test set)

Legend: **bold ✓** = correct (supported by >= 2 captions); ~~strike ✗~~ = hallucinated (no caption mentions it); plain = mentioned by a caption but not supported.

Selection is automatic and reproducible: a third random, a third the lowest F1@10 of `hybrid_learned_adaptive`, a third its highest hallucination rate.

## 1. Image 66635 (random sample)

![66635](http://images.cocodataset.org/val2017/000000066635.jpg)

**Human captions:**

- A desk area with a computer monitor, keyboard and mouse.
- A computer monitor with a keyboard and a mouse.
- a desk top with a monitor and keyboard on it
- a small wood table with a small computer on it
- An apple computer monitor, keyboard and mouse sits on top of a clean wooden desk.

**Ground truth (>= 2 captions):** computer, desk, keyboard, monitor, mouse

**BLIP caption:** a computer on a desk with a keyboard and mouse

**Florence-2 objects:** apple, book, computer keyboard, computer mouse, desk, television

**Florence-2 detailed caption:** The image shows a wooden desk with a computer monitor and keyboard on it. The monitor is white and has a black screen. The keyboard is white with a silver trackpad and there is a white mouse on the right side of the desk. On the left side, there are a few other items on the desk, including a laptop and a notebook. The desk appears to be in a corner of a room with a beige wall and a wooden shelf above it.

**Florence-2 short caption:** A desktop computer sitting on top of a wooden desk.

| Method | F1@10 | Keywords (ranked) |
|---|---|---|
| Captioner: BLIP + TF-IDF unigram (original code) | 0.53 | **mouse** ✓, **keyboard** ✓, **desk** ✓, **computer** ✓ |
| Captioner: BLIP + TF-IDF uni+bigram (original code) | 0.75 | **desk keyboard** ✓, **keyboard mouse** ✓, **mouse** ✓, **computer desk** ✓, **keyboard** ✓, **desk** ✓, **computer** ✓ |
| Captioner: BLIP + KeyBERT | 0.53 | **desk** ✓, **keyboard** ✓, **computer** ✓, **mouse** ✓ |
| VLM only: Florence-2 (objects + detailed caption) | 0.67 | **desk** ✓, ~~television~~ ✗, **computer keyboard** ✓, ~~book~~ ✗, **computer mouse** ✓, apple, ~~image~~ ✗, wooden, **computer** ✓, **monitor** ✓ |
| CLIP zero-shot (1,000-word vocabulary) | 0.40 | **desk** ✓, **monitor** ✓, **computer** ✓, ~~desktop~~ ✗, apple, ~~equipment~~ ✗, ~~laptop~~ ✗, ~~screen~~ ✗, ~~design~~ ✗, ~~rack~~ ✗ |
| Ablation: hybrid without CLIP re-ranking | 0.69 | **desk** ✓, **computer** ✓, **keyboard** ✓, **mouse** ✓, ~~image~~ ✗, ~~television~~ ✗, wooden, **computer keyboard** ✓, ~~book~~ ✗, **computer mouse** ✓ |
| Ablation: captioner candidates + CLIP re-rank | 0.53 | **desk** ✓, **computer** ✓, **keyboard** ✓, **mouse** ✓ |
| Ablation: VLM candidates + CLIP re-rank | 0.75 | **desk** ✓, **monitor** ✓, **computer** ✓, apple, ~~trackpad~~ ✗, **computer keyboard** ✓, **computer mouse** ✓, ~~laptop~~ ✗, ~~screen~~ ✗, **keyboard** ✓ |
| Ablation: hybrid with Florence short caption (no detailed) | 0.69 | **desk** ✓, **computer** ✓, ~~desktop~~ ✗, apple, **computer keyboard** ✓, **computer mouse** ✓, **keyboard** ✓, ~~television~~ ✗, **mouse** ✓, sit |
| Hybrid: captioner ∪ VLM, CLIP re-ranked | 0.82 | **desk** ✓, **computer** ✓, **keyboard** ✓, **mouse** ✓, **monitor** ✓, apple, ~~trackpad~~ ✗, **computer keyboard** ✓, **computer mouse** ✓, ~~laptop~~ ✗ |
| Hybrid + learned re-ranker (top 10) | 0.75 | **desk** ✓, **computer** ✓, ~~desktop~~ ✗, sit, **keyboard** ✓, wooden, apple, **monitor** ✓, **computer keyboard** ✓, **computer mouse** ✓ |
| Hybrid + learned re-ranker, adaptive length | 0.40 | **desk** ✓, **computer** ✓, ~~desktop~~ ✗, sit, **keyboard** ✓ |

## 2. Image 330554 (random sample)

![330554](http://images.cocodataset.org/val2017/000000330554.jpg)

**Human captions:**

- Blender with portions of its contents spilled around it.
- A blender on the counter with liquid in it and spilled on the counter.
- Blender on a messy counter in a kitchen filled with food.
- A blender with liquid sprayed onto the counter top.
- A blender on the c9unter that has spilled everywhere.

**Ground truth (>= 2 captions):** blender, counter, liquid, spill

**BLIP caption:** a blender sitting on a counter in a kitchen

**Florence-2 objects:** blender, power plugs and sockets

**Florence-2 detailed caption:** The image shows a kitchen countertop with a blender on it. The blender is black and silver in color and has a large glass jar on top. The jar is filled with a dark brown liquid, which appears to be a mixture of coffee and other ingredients. There is a power cord plugged into the blender and a few other kitchen utensils scattered around the countertop. The countertop is made of granite and there is a window in the background.

**Florence-2 short caption:** A blender sitting on top of a kitchen counter.

| Method | F1@10 | Keywords (ranked) |
|---|---|---|
| Captioner: BLIP + TF-IDF unigram (original code) | 0.29 | **blender** ✓, **counter** ✓, kitchen, ~~sit~~ ✗ |
| Captioner: BLIP + TF-IDF uni+bigram (original code) | 0.29 | ~~blender sit~~ ✗, counter kitchen, ~~sit counter~~ ✗, **blender** ✓, **counter** ✓, kitchen, ~~sit~~ ✗ |
| Captioner: BLIP + KeyBERT | 0.29 | kitchen, **blender** ✓, **counter** ✓, ~~sit~~ ✗ |
| VLM only: Florence-2 (objects + detailed caption) | 0.14 | **blender** ✓, ~~power plug socket~~ ✗, ~~image~~ ✗, kitchen, ~~countertop~~ ✗, ~~black~~ ✗, ~~silver~~ ✗, ~~color~~ ✗, ~~large~~ ✗, ~~glass~~ ✗ |
| CLIP zero-shot (1,000-word vocabulary) | 0.29 | **blender** ✓, ~~coffee~~ ✗, ~~stove~~ ✗, ~~appliance~~ ✗, ~~countertop~~ ✗, ~~homemade~~ ✗, ~~cutting~~ ✗, ~~juice~~ ✗, ~~machine~~ ✗, **counter** ✓ |
| Ablation: hybrid without CLIP re-ranking | 0.29 | **blender** ✓, kitchen, ~~image~~ ✗, ~~power plug socket~~ ✗, ~~sit~~ ✗, **counter** ✓, ~~countertop~~ ✗, ~~black~~ ✗, ~~silver~~ ✗, ~~color~~ ✗ |
| Ablation: captioner candidates + CLIP re-rank | 0.29 | **blender** ✓, **counter** ✓, kitchen, ~~sit~~ ✗ |
| Ablation: VLM candidates + CLIP re-rank | 0.14 | **blender** ✓, ~~coffee~~ ✗, ~~mixture~~ ✗, ~~countertop~~ ✗, fill, ~~brown~~ ✗, ~~ingredient~~ ✗, ~~plug~~ ✗, ~~large~~ ✗, kitchen |
| Ablation: hybrid with Florence short caption (no detailed) | 0.29 | **blender** ✓, **counter** ✓, kitchen, ~~sit~~ ✗, ~~power plug socket~~ ✗ |
| Hybrid: captioner ∪ VLM, CLIP re-ranked | 0.29 | **blender** ✓, kitchen, ~~coffee~~ ✗, ~~mixture~~ ✗, ~~countertop~~ ✗, **counter** ✓, fill, ~~brown~~ ✗, ~~ingredient~~ ✗, ~~plug~~ ✗ |
| Hybrid + learned re-ranker (top 10) | 0.29 | **blender** ✓, kitchen, **counter** ✓, ~~sit~~ ✗, ~~coffee~~ ✗, fill, ~~image~~ ✗, ~~countertop~~ ✗, ~~brown~~ ✗, ~~large~~ ✗ |
| Hybrid + learned re-ranker, adaptive length | 0.29 | **blender** ✓, kitchen, **counter** ✓, ~~sit~~ ✗ |

## 3. Image 128699 (random sample)

![128699](http://images.cocodataset.org/val2017/000000128699.jpg)

**Human captions:**

- A man that has a skateboard in the air.
- A MAN IS JUMPING ON HIS SKATE BOARD IN THE SKY
- A boy jumping on a brick patterned ramp on his skateboard.
- A photo of a man doing a trick on his skateboard.
- A man makes a jump on his skateboard before a crowd.

**Ground truth (>= 2 captions):** jump, man, skateboard

**BLIP caption:** a man doing a trick on a skateboard

**Florence-2 objects:** baseball cap, person, skateboard, sunglasses

**Florence-2 detailed caption:** The image shows a skateboarder in mid-air, performing a trick on a brick wall. He is wearing a grey t-shirt, blue jeans, and a black baseball cap. His skateboard is black and white and he is in the middle of a jump. The background shows a cityscape with buildings and a blue sky with white clouds. There are a few people standing on the wall watching the trick.

**Florence-2 short caption:** A man riding a skateboard on top of a brick wall.

| Method | F1@10 | Keywords (ranked) |
|---|---|---|
| Captioner: BLIP + TF-IDF unigram (original code) | 0.31 | trick, doing, **skateboard** ✓, **man** ✓ |
| Captioner: BLIP + TF-IDF uni+bigram (original code) | 0.31 | **man** ✓, trick skateboard, trick, doing, **skateboard** ✓ |
| Captioner: BLIP + KeyBERT | 0.31 | **skateboard** ✓, trick, **man** ✓, doing |
| VLM only: Florence-2 (objects + detailed caption) | 0.15 | ~~person~~ ✗, **skateboard** ✓, ~~baseball cap~~ ✗, ~~sunglass~~ ✗, ~~image~~ ✗, ~~skateboarder~~ ✗, ~~mid~~ ✗, air, ~~perform~~ ✗, trick |
| CLIP zero-shot (1,000-word vocabulary) | 0.31 | skate, ~~skateboarder~~ ✗, **skateboard** ✓, ~~stunt~~ ✗, **jump** ✓, ~~rider~~ ✗, ~~flight~~ ✗, ~~ledge~~ ✗, ~~snowboarder~~ ✗, ~~perform~~ ✗ |
| Ablation: hybrid without CLIP re-ranking | 0.31 | **skateboard** ✓, trick, ~~image~~ ✗, **man** ✓, ~~person~~ ✗, ~~skateboarder~~ ✗, ~~baseball cap~~ ✗, ~~mid~~ ✗, air, ~~sunglass~~ ✗ |
| Ablation: captioner candidates + CLIP re-rank | 0.31 | **skateboard** ✓, trick, doing, **man** ✓ |
| Ablation: VLM candidates + CLIP re-rank | 0.31 | **skateboard** ✓, ~~skateboarder~~ ✗, **jump** ✓, ~~perform~~ ✗, air, trick, ~~wear~~ ✗, ~~background~~ ✗, ~~jean~~ ✗, ~~person~~ ✗ |
| Ablation: hybrid with Florence short caption (no detailed) | 0.31 | **skateboard** ✓, **man** ✓, ~~ride~~ ✗, trick, doing, ~~person~~ ✗, brick, ~~wall~~ ✗, ~~baseball cap~~ ✗, ~~sunglass~~ ✗ |
| Hybrid: captioner ∪ VLM, CLIP re-ranked | 0.31 | **skateboard** ✓, trick, ~~skateboarder~~ ✗, **jump** ✓, ~~perform~~ ✗, air, doing, ~~wear~~ ✗, ~~background~~ ✗, ~~jean~~ ✗ |
| Hybrid + learned re-ranker (top 10) | 0.46 | **skateboard** ✓, **man** ✓, ~~ride~~ ✗, ~~skateboarder~~ ✗, ~~wall~~ ✗, trick, brick, **jump** ✓, air, ~~person~~ ✗ |
| Hybrid + learned re-ranker, adaptive length | 0.31 | **skateboard** ✓, **man** ✓, ~~ride~~ ✗, ~~skateboarder~~ ✗, ~~wall~~ ✗, trick, brick |

## 4. Image 432898 (random sample)

![432898](http://images.cocodataset.org/val2017/000000432898.jpg)

**Human captions:**

- The man is flying his kite in the sky.
- A man standing on a lush green field under a kite.
- A an flying a kite in a field away from parked cars and other flying kites.
- Man flying kite in open field near RV park.
- A man is bluing a kite in an open area.

**Ground truth (>= 2 captions):** field, fly, kite, man, open

**BLIP caption:** a man flying a kite

**Florence-2 objects:** balloon, car, flag, kite

**Florence-2 detailed caption:** The image shows a large open field with a group of people flying kites in the sky. The sky is cloudy and the grass is green. In the foreground, there is a man wearing a white t-shirt and khaki shorts, holding a kite in his hand. He is walking towards the kite with a smile on his face. Behind him, there are several other kites of different colors and designs, including red, blue, and white. There are also several tents and tents set up in the background, suggesting that this is an outdoor event or festival.

**Florence-2 short caption:** A man flying a kite in a field of people.

| Method | F1@10 | Keywords (ranked) |
|---|---|---|
| Captioner: BLIP + TF-IDF unigram (original code) | 0.40 | **kite** ✓, **fly** ✓, **man** ✓ |
| Captioner: BLIP + TF-IDF uni+bigram (original code) | 0.55 | **fly kite** ✓, **man fly** ✓, **kite** ✓, **fly** ✓, **man** ✓ |
| Captioner: BLIP + KeyBERT | 0.40 | **kite** ✓, **fly** ✓, **man** ✓ |
| VLM only: Florence-2 (objects + detailed caption) | 0.40 | **kite** ✓, ~~flag~~ ✗, car, ~~balloon~~ ✗, ~~image~~ ✗, ~~large~~ ✗, **open** ✓, **field** ✓, ~~group~~ ✗, ~~people~~ ✗ |
| CLIP zero-shot (1,000-word vocabulary) | 0.13 | ~~balloon~~ ✗, ~~throw~~ ✗, ~~event~~ ✗, ~~landing~~ ✗, **field** ✓, ~~playing~~ ✗, ~~stunt~~ ✗, ~~play~~ ✗, ~~setting~~ ✗, ~~flight~~ ✗ |
| Ablation: hybrid without CLIP re-ranking | 0.67 | **kite** ✓, **man** ✓, **fly** ✓, ~~image~~ ✗, ~~flag~~ ✗, ~~large~~ ✗, car, **open** ✓, ~~balloon~~ ✗, **field** ✓ |
| Ablation: captioner candidates + CLIP re-rank | 0.40 | **kite** ✓, **fly** ✓, **man** ✓ |
| Ablation: VLM candidates + CLIP re-rank | 0.40 | **kite** ✓, ~~festival~~ ✗, ~~balloon~~ ✗, ~~event~~ ✗, **field** ✓, ~~tent~~ ✗, ~~outdoor~~ ✗, ~~background~~ ✗, ~~foreground~~ ✗, **open** ✓ |
| Ablation: hybrid with Florence short caption (no detailed) | 0.53 | **kite** ✓, **fly** ✓, **man** ✓, ~~balloon~~ ✗, **field** ✓, ~~people~~ ✗, ~~flag~~ ✗, car |
| Hybrid: captioner ∪ VLM, CLIP re-ranked | 0.53 | **kite** ✓, ~~festival~~ ✗, **fly** ✓, **man** ✓, ~~balloon~~ ✗, ~~event~~ ✗, **field** ✓, ~~tent~~ ✗, ~~outdoor~~ ✗, ~~background~~ ✗ |
| Hybrid + learned re-ranker (top 10) | 0.53 | **kite** ✓, **field** ✓, **man** ✓, **fly** ✓, ~~people~~ ✗, ~~balloon~~ ✗, ~~festival~~ ✗, ~~event~~ ✗, ~~background~~ ✗, ~~group~~ ✗ |
| Hybrid + learned re-ranker, adaptive length | 0.53 | **kite** ✓, **field** ✓, **man** ✓, **fly** ✓, ~~people~~ ✗ |

## 5. Image 146498 (random sample)

![146498](http://images.cocodataset.org/val2017/000000146498.jpg)

**Human captions:**

- A green street sign next to a dirt field by a playground.
- A street sign is in front of gravel, a sidewalk, and a fence.
- A street sign is pictured on a hill behind some fences.
- A street sign marks the intersection of S Lane St. and 12th Ave S.
- A street sign at the corner of S Lane St and 12th Ave.

**Ground truth (>= 2 captions):** fence, sign, street

**BLIP caption:** a green and white street sign

**Florence-2 objects:** awning, car, pay phone, street sign

**Florence-2 detailed caption:** The image shows a street sign on a pole in the middle of a construction site. The sign is green in color and has the words "S Lane St 600" and "12th Ave S" written on it. The street sign is attached to a metal pole and is located on the right side of the image. In the background, there are buildings and trees, indicating that the site is located in a residential area. The sky is overcast and the ground is covered in gravel.

**Florence-2 short caption:** A green street sign sitting on the side of a road.

| Method | F1@10 | Keywords (ranked) |
|---|---|---|
| Captioner: BLIP + TF-IDF unigram (original code) | 0.31 | **sign** ✓, green, **street** ✓, ~~white~~ ✗ |
| Captioner: BLIP + TF-IDF uni+bigram (original code) | 0.41 | ~~white street~~ ✗, ~~green white~~ ✗, **street sign** ✓, **sign** ✓, green, **street** ✓, ~~white~~ ✗ |
| Captioner: BLIP + KeyBERT | 0.31 | **sign** ✓, **street** ✓, green, ~~white~~ ✗ |
| VLM only: Florence-2 (objects + detailed caption) | 0.41 | **street sign** ✓, ~~pay phone~~ ✗, ~~car~~ ✗, ~~awning~~ ✗, ~~image~~ ✗, **street** ✓, **sign** ✓, ~~pole~~ ✗, ~~middle~~ ✗, ~~construction~~ ✗ |
| CLIP zero-shot (1,000-word vocabulary) | 0.15 | lane, **sign** ✓, intersection, ~~roadway~~ ✗, ~~area~~ ✗, ~~hood~~ ✗, ~~place~~ ✗, ~~ramp~~ ✗, ~~stop~~ ✗, ~~neighborhood~~ ✗ |
| Ablation: hybrid without CLIP re-ranking | 0.41 | green, **street** ✓, **sign** ✓, ~~image~~ ✗, **street sign** ✓, ~~pay phone~~ ✗, ~~white~~ ✗, ~~car~~ ✗, ~~awning~~ ✗, ~~pole~~ ✗ |
| Ablation: captioner candidates + CLIP re-rank | 0.31 | **sign** ✓, **street** ✓, green, ~~white~~ ✗ |
| Ablation: VLM candidates + CLIP re-rank | 0.41 | **street sign** ✓, **sign** ✓, ~~area~~ ✗, ~~site~~ ✗, ~~indicate~~ ✗, ~~middle~~ ✗, ~~locate~~ ✗, **street** ✓, ~~cover~~ ✗, ~~residential~~ ✗ |
| Ablation: hybrid with Florence short caption (no detailed) | 0.41 | **sign** ✓, **street** ✓, green, **street sign** ✓, ~~road~~ ✗, ~~white~~ ✗, ~~sit~~ ✗, ~~awning~~ ✗, ~~car~~ ✗, ~~pay phone~~ ✗ |
| Hybrid: captioner ∪ VLM, CLIP re-ranked | 0.41 | **sign** ✓, **street** ✓, **street sign** ✓, green, ~~area~~ ✗, ~~site~~ ✗, ~~indicate~~ ✗, ~~middle~~ ✗, ~~locate~~ ✗, ~~cover~~ ✗ |
| Hybrid + learned re-ranker (top 10) | 0.41 | **sign** ✓, **street** ✓, green, ~~road~~ ✗, **street sign** ✓, ~~sit~~ ✗, ~~area~~ ✗, ~~pole~~ ✗, ~~white~~ ✗, ~~image~~ ✗ |
| Hybrid + learned re-ranker, adaptive length | 0.41 | **sign** ✓, **street** ✓, green, ~~road~~ ✗, **street sign** ✓, ~~sit~~ ✗ |

## 6. Image 579655 (random sample)

![579655](http://images.cocodataset.org/val2017/000000579655.jpg)

**Human captions:**

- A woman holding a phone in one hand up to her ear.
- A woman talking on a phone sitting next to glasses.
- A woman talking on the phone looks in the distance.
- A woman sitting in front of several glasses, talking on her phone.
- A woman with dark hair with a phone to her ear

**Ground truth (>= 2 captions):** ear, glass, phone, sit, talk, woman

**BLIP caption:** a woman sitting at a table talking on a cell

**Florence-2 objects:** human face, woman

**Florence-2 detailed caption:** The image is a black and white portrait of a young woman sitting in a kitchen. She is holding a mobile phone to her ear and appears to be deep in thought. The woman has shoulder-length dark hair and is wearing a t-shirt. She has a serious expression on her face and is looking off to the side. In the background, there are shelves with various kitchen utensils and dishes. The overall mood of the image is somber and contemplative.

**Florence-2 short caption:** A woman talking on a cell phone in a kitchen.

| Method | F1@10 | Keywords (ranked) |
|---|---|---|
| Captioner: BLIP + TF-IDF unigram (original code) | 0.37 | **talk** ✓, ~~cell~~ ✗, **woman** ✓, ~~table~~ ✗, **sit** ✓ |
| Captioner: BLIP + TF-IDF uni+bigram (original code) | 0.44 | ~~table talk~~ ✗, ~~talk cell~~ ✗, **talk** ✓, **woman sit** ✓, ~~cell~~ ✗, ~~sit table~~ ✗, **woman** ✓, ~~table~~ ✗, **sit** ✓ |
| Captioner: BLIP + KeyBERT | 0.37 | ~~cell~~ ✗, **woman** ✓, ~~table~~ ✗, **talk** ✓, **sit** ✓ |
| VLM only: Florence-2 (objects + detailed caption) | 0.25 | **woman** ✓, ~~human face~~ ✗, ~~image~~ ✗, ~~black~~ ✗, ~~white~~ ✗, ~~portrait~~ ✗, ~~young~~ ✗, **sit** ✓, ~~kitchen~~ ✗, hold |
| CLIP zero-shot (1,000-word vocabulary) | 0.12 | ~~pond~~ ✗, **woman** ✓, ~~striped~~ ✗, ~~gaze~~ ✗, ~~girl~~ ✗, ~~jar~~ ✗, ~~listen~~ ✗, ~~jean~~ ✗, ~~sill~~ ✗, ~~friend~~ ✗ |
| Ablation: hybrid without CLIP re-ranking | 0.37 | **woman** ✓, **sit** ✓, ~~image~~ ✗, ~~black~~ ✗, ~~human face~~ ✗, ~~table~~ ✗, ~~white~~ ✗, ~~portrait~~ ✗, **talk** ✓, ~~cell~~ ✗ |
| Ablation: captioner candidates + CLIP re-rank | 0.37 | **woman** ✓, **talk** ✓, **sit** ✓, ~~table~~ ✗, ~~cell~~ ✗ |
| Ablation: VLM candidates + CLIP re-rank | 0.12 | **woman** ✓, ~~contemplative~~ ✗, ~~expression~~ ✗, ~~somber~~ ✗, ~~face~~ ✗, ~~portrait~~ ✗, ~~young~~ ✗, ~~think~~ ✗, hold, look |
| Ablation: hybrid with Florence short caption (no detailed) | 0.50 | **woman** ✓, **talk** ✓, ~~cell~~ ✗, **sit** ✓, ~~human face~~ ✗, **phone** ✓, ~~kitchen~~ ✗, ~~table~~ ✗ |
| Hybrid: captioner ∪ VLM, CLIP re-ranked | 0.25 | **woman** ✓, **sit** ✓, ~~contemplative~~ ✗, ~~expression~~ ✗, ~~somber~~ ✗, ~~face~~ ✗, ~~portrait~~ ✗, ~~young~~ ✗, ~~think~~ ✗, hold |
| Hybrid + learned re-ranker (top 10) | 0.50 | **woman** ✓, **talk** ✓, **sit** ✓, **phone** ✓, ~~kitchen~~ ✗, hold, look, ~~cell~~ ✗, ~~face~~ ✗, ~~young~~ ✗ |
| Hybrid + learned re-ranker, adaptive length | 0.50 | **woman** ✓, **talk** ✓, **sit** ✓, **phone** ✓ |

## 7. Image 36678 (failure: lowest hybrid_learned_adaptive F1@10)

![36678](http://images.cocodataset.org/val2017/000000036678.jpg)

**Human captions:**

- The Big Ben clock tower towering over the city of London.
- Old English castle sitting on side of river.
- The Thames river near Westminster on a cloudy evening.
- A large cathedral and clocktower building sits in front of an ocean with ferry and sailboats riding past.
- A scenic river view with the a palace in the background.

**Ground truth (>= 2 captions):** river, sit

**BLIP caption:** the sky is cloudy

**Florence-2 objects:** boat, buoy, clock, flag

**Florence-2 detailed caption:** The image shows the Palace of Westminster and the Houses of Parliament in London, UK. The palace is a large, ornate building with multiple levels and spires, and it is lit up with orange and yellow lights. The clock tower of Big Ben is visible in the background, with the British flag flying on top. The sky is cloudy and the water is calm, with a few boats visible on the right side of the image. The image appears to be taken at dusk or early morning.

**Florence-2 short caption:** A view of a large building with a clock tower in the background.

| Method | F1@10 | Keywords (ranked) |
|---|---|---|
| Captioner: BLIP + TF-IDF unigram (original code) | 0.00 | cloudy, ~~sky~~ ✗ |
| Captioner: BLIP + TF-IDF uni+bigram (original code) | 0.00 | cloudy, ~~sky~~ ✗ |
| Captioner: BLIP + KeyBERT | 0.00 | cloudy, ~~sky~~ ✗ |
| VLM only: Florence-2 (objects + detailed caption) | 0.00 | ~~boat~~ ✗, ~~buoy~~ ✗, clock, ~~flag~~ ✗, ~~image~~ ✗, palace, large, ~~ornate~~ ✗, ~~build~~ ✗, ~~multiple~~ ✗ |
| CLIP zero-shot (1,000-word vocabulary) | 0.00 | background, ~~left~~ ✗, ~~home~~ ✗, ~~size~~ ✗, ~~center~~ ✗, ~~place~~ ✗, ~~ledge~~ ✗, ~~peel~~ ✗, ~~bridge~~ ✗, view |
| Ablation: hybrid without CLIP re-ranking | 0.00 | ~~boat~~ ✗, ~~sky~~ ✗, cloudy, clock, ~~flag~~ ✗, ~~image~~ ✗, ~~buoy~~ ✗, palace, large, ~~ornate~~ ✗ |
| Ablation: captioner candidates + CLIP re-rank | 0.00 | cloudy, ~~sky~~ ✗ |
| Ablation: VLM candidates + CLIP re-rank | 0.00 | clock, ~~flag~~ ✗, ~~boat~~ ✗, ~~british~~ ✗, ~~spire~~ ✗, background, large, tower, palace, ~~right~~ ✗ |
| Ablation: hybrid with Florence short caption (no detailed) | 0.00 | clock, background, view, large, tower, ~~build~~ ✗, ~~flag~~ ✗, ~~boat~~ ✗, ~~buoy~~ ✗, cloudy |
| Hybrid: captioner ∪ VLM, CLIP re-ranked | 0.00 | clock, ~~flag~~ ✗, ~~boat~~ ✗, cloudy, ~~sky~~ ✗, ~~british~~ ✗, ~~spire~~ ✗, background, large, tower |
| Hybrid + learned re-ranker (top 10) | 0.00 | clock, background, large, view, tower, ~~build~~ ✗, ~~boat~~ ✗, ~~sky~~ ✗, ~~image~~ ✗, ~~flag~~ ✗ |
| Hybrid + learned re-ranker, adaptive length | 0.00 | clock, background, large, view, tower |

## 8. Image 129062 (failure: lowest hybrid_learned_adaptive F1@10)

![129062](http://images.cocodataset.org/val2017/000000129062.jpg)

**Human captions:**

- A hotdog stand with outside seating and bright lights.
- Outdoor patio and front of a bar that serves hot dogs
- Parking meters are in front of an eating establishment.
- A picture of a store by a street.
- A city street scene of a restaurant with tables outside.

**Ground truth (>= 2 captions):** street

**BLIP caption:** a parking meter sitting on the side of a road

**Florence-2 objects:** umbrella, window

**Florence-2 detailed caption:** The image shows the exterior of a restaurant with a red awning. The restaurant is located on a street corner with a brick building on the right side and a tree on the left side. The building has a large window on the top and a sign that reads "Restaurant" above the entrance. There are several tables and benches outside the restaurant, and a blue and white umbrella is visible on the sidewalk in front of the building. A parking meter is visible in the foreground. The sky is overcast and the overall mood of the image is gloomy.

**Florence-2 short caption:** A man walking past a restaurant with a blue umbrella.

| Method | F1@10 | Keywords (ranked) |
|---|---|---|
| Captioner: BLIP + TF-IDF unigram (original code) | 0.00 | meter, parking, ~~road~~ ✗, ~~sit~~ ✗ |
| Captioner: BLIP + TF-IDF uni+bigram (original code) | 0.00 | ~~meter sitting~~ ✗, meter, parking meter, ~~sit road~~ ✗, parking, ~~road~~ ✗, ~~sit~~ ✗ |
| Captioner: BLIP + KeyBERT | 0.00 | parking, meter, ~~road~~ ✗, ~~sit~~ ✗ |
| VLM only: Florence-2 (objects + detailed caption) | 0.18 | ~~umbrella~~ ✗, ~~window~~ ✗, ~~image~~ ✗, ~~exterior~~ ✗, restaurant, ~~red~~ ✗, ~~awning~~ ✗, ~~locate~~ ✗, **street** ✓, ~~corner~~ ✗ |
| CLIP zero-shot (1,000-word vocabulary) | 0.00 | restaurant, patio, ~~dining~~ ✗, ~~closed~~ ✗, bar, outdoor, ~~grill~~ ✗, ~~cafe~~ ✗, ~~corner~~ ✗, outside |
| Ablation: hybrid without CLIP re-ranking | 0.00 | parking, ~~umbrella~~ ✗, meter, ~~window~~ ✗, ~~image~~ ✗, ~~exterior~~ ✗, restaurant, ~~sit~~ ✗, ~~red~~ ✗, ~~road~~ ✗ |
| Ablation: captioner candidates + CLIP re-rank | 0.00 | parking, ~~sit~~ ✗, meter, ~~road~~ ✗ |
| Ablation: VLM candidates + CLIP re-rank | 0.00 | ~~umbrella~~ ✗, ~~awning~~ ✗, ~~window~~ ✗, restaurant, ~~corner~~ ✗, ~~exterior~~ ✗, ~~entrance~~ ✗, ~~sidewalk~~ ✗, ~~visible~~ ✗, ~~foreground~~ ✗ |
| Ablation: hybrid with Florence short caption (no detailed) | 0.00 | ~~umbrella~~ ✗, restaurant, ~~walk~~ ✗, parking, ~~window~~ ✗, ~~sit~~ ✗, ~~blue~~ ✗, meter, ~~man~~ ✗, ~~road~~ ✗ |
| Hybrid: captioner ∪ VLM, CLIP re-ranked | 0.00 | ~~umbrella~~ ✗, parking, ~~awning~~ ✗, ~~window~~ ✗, restaurant, meter, ~~corner~~ ✗, ~~exterior~~ ✗, ~~entrance~~ ✗, ~~sidewalk~~ ✗ |
| Hybrid + learned re-ranker (top 10) | 0.00 | restaurant, ~~umbrella~~ ✗, ~~walk~~ ✗, ~~sit~~ ✗, parking, ~~corner~~ ✗, ~~awning~~ ✗, ~~man~~ ✗, ~~window~~ ✗, ~~blue~~ ✗ |
| Hybrid + learned re-ranker, adaptive length | 0.00 | restaurant, ~~umbrella~~ ✗, ~~walk~~ ✗ |

## 9. Image 221872 (failure: lowest hybrid_learned_adaptive F1@10)

![221872](http://images.cocodataset.org/val2017/000000221872.jpg)

**Human captions:**

- A tray with carrots, snap beans, mash potatoes and an egg.
- A tray with carrots, peas, rice, and a hard boiled egg.
- Various foods served in a tray with different compartments.
- A serving of rice, carrots, green pod beans and an egg each in their own small plastic containers.
- Four containers of cooked rice, carrots, beans and an egg

**Ground truth (>= 2 captions):** bean, carrot, container, egg, rice, serve, tray

**BLIP caption:** the tray is blue

**Florence-2 objects:** bowl, carrot, egg, fork, green beans

**Florence-2 detailed caption:** The image shows a bento box with three compartments. The first compartment on the left is pink and has a serving of white rice with a sprig of parsley on top. The second compartment in the middle is orange and has two carrots on it. The third compartment is blue and has green beans in it. There is also a hard boiled egg on the right side of the box. The box is placed on a black table with a fork and knife on the side.

**Florence-2 short caption:** A bento box filled with different types of food.

| Method | F1@10 | Keywords (ranked) |
|---|---|---|
| Captioner: BLIP + TF-IDF unigram (original code) | 0.12 | **tray** ✓, ~~blue~~ ✗ |
| Captioner: BLIP + TF-IDF uni+bigram (original code) | 0.12 | **tray** ✓, ~~blue~~ ✗ |
| Captioner: BLIP + KeyBERT | 0.12 | **tray** ✓, ~~blue~~ ✗ |
| VLM only: Florence-2 (objects + detailed caption) | 0.35 | ~~bowl~~ ✗, **carrot** ✓, green bean, ~~fork~~ ✗, **egg** ✓, ~~image~~ ✗, compartment, ~~leave~~ ✗, ~~pink~~ ✗, **serve** ✓ |
| CLIP zero-shot (1,000-word vocabulary) | 0.12 | ~~meal~~ ✗, ~~lunch~~ ✗, ~~spread~~ ✗, ~~picnic~~ ✗, food, ~~breakfast~~ ✗, ~~graze~~ ✗, **container** ✓, ~~dinner~~ ✗, ~~platter~~ ✗ |
| Ablation: hybrid without CLIP re-ranking | 0.35 | ~~blue~~ ✗, **carrot** ✓, ~~fork~~ ✗, **egg** ✓, ~~bowl~~ ✗, ~~image~~ ✗, **tray** ✓, compartment, green bean, ~~leave~~ ✗ |
| Ablation: captioner candidates + CLIP re-rank | 0.12 | **tray** ✓, ~~blue~~ ✗ |
| Ablation: VLM candidates + CLIP re-rank | 0.35 | **carrot** ✓, **egg** ✓, ~~fork~~ ✗, compartment, green bean, **rice** ✓, ~~bowl~~ ✗, ~~image~~ ✗, ~~table~~ ✗, ~~right~~ ✗ |
| Ablation: hybrid with Florence short caption (no detailed) | 0.35 | food, green bean, **carrot** ✓, ~~bowl~~ ✗, ~~box~~ ✗, **egg** ✓, **tray** ✓, ~~fill~~ ✗, ~~fork~~ ✗, different |
| Hybrid: captioner ∪ VLM, CLIP re-ranked | 0.35 | **carrot** ✓, **egg** ✓, ~~fork~~ ✗, ~~blue~~ ✗, compartment, green bean, **rice** ✓, ~~bowl~~ ✗, ~~image~~ ✗, ~~table~~ ✗ |
| Hybrid + learned re-ranker (top 10) | 0.24 | food, ~~box~~ ✗, **carrot** ✓, ~~fill~~ ✗, ~~image~~ ✗, ~~bowl~~ ✗, ~~table~~ ✗, green bean, ~~type~~ ✗, **egg** ✓ |
| Hybrid + learned re-ranker, adaptive length | 0.00 | food |

## 10. Image 230362 (failure: lowest hybrid_learned_adaptive F1@10)

![230362](http://images.cocodataset.org/val2017/000000230362.jpg)

**Human captions:**

- Dark clouds moving in over a harbor full of moored sailboats.
- Nice open stretches of land that is alive.
- sailboats at a dock waiting for a storm to pass
- A dark cloud looms behind boats docked in a harbor.
- Several sailboats are docked at a lake under cloudy skies.

**Ground truth (>= 2 captions):** cloud, dark, dock, harbor, sailboat

**BLIP caption:** the water is calm

**Florence-2 objects:** boat

**Florence-2 detailed caption:** The image shows a marina with several sailboats docked in the water. The boats are of different sizes and colors, including white, blue, and yellow. The water is calm and reflects the colors of the sky. In the background, there are trees and buildings visible. The sky is cloudy and the sun is setting, casting a warm glow over the scene. The overall mood of the image is peaceful and serene.

**Florence-2 short caption:** A bunch of boats that are sitting in the water.

| Method | F1@10 | Keywords (ranked) |
|---|---|---|
| Captioner: BLIP + TF-IDF unigram (original code) | 0.00 | ~~calm~~ ✗, ~~water~~ ✗ |
| Captioner: BLIP + TF-IDF uni+bigram (original code) | 0.00 | ~~calm~~ ✗, ~~water~~ ✗ |
| Captioner: BLIP + KeyBERT | 0.00 | ~~water~~ ✗, ~~calm~~ ✗ |
| VLM only: Florence-2 (objects + detailed caption) | 0.27 | boat, ~~image~~ ✗, ~~marina~~ ✗, **sailboat** ✓, **dock** ✓, ~~water~~ ✗, ~~different~~ ✗, ~~size~~ ✗, ~~color~~ ✗, ~~include~~ ✗ |
| CLIP zero-shot (1,000-word vocabulary) | 0.27 | **harbor** ✓, ~~sail~~ ✗, **dock** ✓, ~~burn~~ ✗, ~~peel~~ ✗, ~~setting~~ ✗, ~~calm~~ ✗, nice, boat, ~~foreground~~ ✗ |
| Ablation: hybrid without CLIP re-ranking | 0.27 | boat, ~~water~~ ✗, ~~calm~~ ✗, ~~image~~ ✗, ~~marina~~ ✗, **sailboat** ✓, **dock** ✓, ~~different~~ ✗, ~~size~~ ✗, ~~color~~ ✗ |
| Ablation: captioner candidates + CLIP re-rank | 0.00 | ~~calm~~ ✗, ~~water~~ ✗ |
| Ablation: VLM candidates + CLIP re-rank | 0.27 | boat, **sailboat** ✓, **dock** ✓, ~~marina~~ ✗, ~~calm~~ ✗, sky, ~~scene~~ ✗, ~~visible~~ ✗, ~~different~~ ✗, ~~peaceful~~ ✗ |
| Ablation: hybrid with Florence short caption (no detailed) | 0.00 | boat, ~~water~~ ✗, ~~calm~~ ✗, ~~sit~~ ✗, ~~bunch~~ ✗ |
| Hybrid: captioner ∪ VLM, CLIP re-ranked | 0.27 | ~~calm~~ ✗, boat, ~~water~~ ✗, **sailboat** ✓, **dock** ✓, ~~marina~~ ✗, sky, ~~scene~~ ✗, ~~visible~~ ✗, ~~different~~ ✗ |
| Hybrid + learned re-ranker (top 10) | 0.27 | boat, ~~water~~ ✗, ~~calm~~ ✗, ~~sit~~ ✗, **sailboat** ✓, **dock** ✓, sky, ~~bunch~~ ✗, ~~image~~ ✗, ~~background~~ ✗ |
| Hybrid + learned re-ranker, adaptive length | 0.00 | boat, ~~water~~ ✗ |

## 11. Image 297427 (failure: lowest hybrid_learned_adaptive F1@10)

![297427](http://images.cocodataset.org/val2017/000000297427.jpg)

**Human captions:**

- A man holding a cheeseburger made out of donuts.
- A cheeseburger is topped with a glazed doughnut.
- there is a burger that is topped with a donut
- A hamburger stuffed with fillings but a glazed doughnut in place of the top bun.
- A burger with a doughnut for the bun.

**Ground truth (>= 2 captions):** bun, burger, cheeseburger, donut, doughnut, glaze

**BLIP caption:** a person holding a dont with a dont

**Florence-2 objects:** doughnut, lettuce, person, sandwich

**Florence-2 detailed caption:** The image shows a person holding a large donut in their hand. The donut is golden brown and has a glazed glaze on top. It is placed in a white paper wrapper and is filled with lettuce, bacon, and cheese. The background is blurred, but it appears to be an outdoor setting with people walking around.

**Florence-2 short caption:** A person holding a bagel with a hamburger and cheese on it.

| Method | F1@10 | Keywords (ranked) |
|---|---|---|
| Captioner: BLIP + TF-IDF unigram (original code) | 0.00 | hold, ~~person~~ ✗ |
| Captioner: BLIP + TF-IDF uni+bigram (original code) | 0.00 | ~~person hold~~ ✗, hold, ~~person~~ ✗ |
| Captioner: BLIP + KeyBERT | 0.00 | hold, ~~person~~ ✗, ~~not~~ ✗ |
| VLM only: Florence-2 (objects + detailed caption) | 0.25 | ~~sandwich~~ ✗, ~~person~~ ✗, **doughnut** ✓, ~~lettuce~~ ✗, ~~image~~ ✗, hold, ~~large~~ ✗, **donut** ✓, ~~hand~~ ✗, ~~golden~~ ✗ |
| CLIP zero-shot (1,000-word vocabulary) | 0.25 | **doughnut** ✓, **donut** ✓, ~~food~~ ✗, ~~size~~ ✗, ~~healthy~~ ✗, ~~eating~~ ✗, ~~large~~ ✗, ~~lunch~~ ✗, ~~snack~~ ✗, ~~sized~~ ✗ |
| Ablation: hybrid without CLIP re-ranking | 0.25 | ~~person~~ ✗, hold, ~~lettuce~~ ✗, ~~image~~ ✗, ~~sandwich~~ ✗, **doughnut** ✓, ~~large~~ ✗, **donut** ✓, ~~hand~~ ✗, ~~golden~~ ✗ |
| Ablation: captioner candidates + CLIP re-rank | 0.00 | ~~not~~ ✗, hold, ~~person~~ ✗ |
| Ablation: VLM candidates + CLIP re-rank | 0.37 | ~~lettuce~~ ✗, **doughnut** ✓, ~~person~~ ✗, **donut** ✓, ~~large~~ ✗, **glaze** ✓, ~~sandwich~~ ✗, ~~bacon~~ ✗, ~~wrapper~~ ✗, ~~brown~~ ✗ |
| Ablation: hybrid with Florence short caption (no detailed) | 0.12 | ~~person~~ ✗, hold, hamburger, **doughnut** ✓, ~~sandwich~~ ✗, ~~bagel~~ ✗, ~~lettuce~~ ✗, ~~not~~ ✗, ~~cheese~~ ✗ |
| Hybrid: captioner ∪ VLM, CLIP re-ranked | 0.37 | ~~person~~ ✗, ~~lettuce~~ ✗, hold, **doughnut** ✓, **donut** ✓, ~~large~~ ✗, **glaze** ✓, ~~sandwich~~ ✗, ~~bacon~~ ✗, ~~wrapper~~ ✗ |
| Hybrid + learned re-ranker (top 10) | 0.25 | ~~person~~ ✗, hold, hamburger, **doughnut** ✓, ~~cheese~~ ✗, ~~large~~ ✗, ~~sandwich~~ ✗, **donut** ✓, ~~bagel~~ ✗, ~~image~~ ✗ |
| Hybrid + learned re-ranker, adaptive length | 0.00 | ~~person~~ ✗, hold, hamburger |

## 12. Image 308793 (failure: lowest hybrid_learned_adaptive F1@10)

![308793](http://images.cocodataset.org/val2017/000000308793.jpg)

**Human captions:**

- Two skiers heading up the side of a mountain
- a man in skies is walking in the snow
- A pair of skiers walking up a side of mountain.
- two men standing in some sand walking up a hill
- A person walking in the snow with skis on their back.

**Ground truth (>= 2 captions):** man, mountain, skier, snow, walk

**BLIP caption:** a pair of ski poles

**Florence-2 objects:** footwear, person, ski

**Florence-2 detailed caption:** The image shows a person climbing up a rocky cliff. The person is wearing a red and orange backpack and is holding an orange snowboard. The sky is blue and there are a few clouds in the background. On the left side of the image, there is a person's hand holding a purple ice axe. The ice axe has a purple strap attached to it. The ground is covered in snow and there is some rocks and shrubs scattered around.

**Florence-2 short caption:** A person climbing up a rock with a pair of ice axes.

| Method | F1@10 | Keywords (ranked) |
|---|---|---|
| Captioner: BLIP + TF-IDF unigram (original code) | 0.00 | ~~pole~~ ✗, pair, ski |
| Captioner: BLIP + TF-IDF uni+bigram (original code) | 0.00 | ~~ski pole~~ ✗, ~~pole~~ ✗, pair, ski |
| Captioner: BLIP + KeyBERT | 0.00 | ski, ~~pole~~ ✗, pair |
| VLM only: Florence-2 (objects + detailed caption) | 0.00 | person, ski, ~~footwear~~ ✗, ~~image~~ ✗, ~~climb~~ ✗, ~~rocky~~ ✗, ~~cliff~~ ✗, ~~wear~~ ✗, ~~red~~ ✗, ~~orange~~ ✗ |
| CLIP zero-shot (1,000-word vocabulary) | 0.13 | ~~steep~~ ✗, ~~climb~~ ✗, skiing, **skier** ✓, ~~boarding~~ ✗, ~~backpack~~ ✗, ~~snowboarder~~ ✗, ~~slide~~ ✗, ~~trail~~ ✗, ~~guide~~ ✗ |
| Ablation: hybrid without CLIP re-ranking | 0.00 | person, ski, ~~image~~ ✗, pair, ~~climb~~ ✗, ~~footwear~~ ✗, ~~pole~~ ✗, ~~rocky~~ ✗, ~~cliff~~ ✗, ~~wear~~ ✗ |
| Ablation: captioner candidates + CLIP re-rank | 0.00 | ski, pair, ~~pole~~ ✗ |
| Ablation: VLM candidates + CLIP re-rank | 0.00 | ~~climb~~ ✗, person, ~~backpack~~ ✗, ~~ground~~ ✗, ~~snowboard~~ ✗, ski, ~~cliff~~ ✗, ~~rock~~ ✗, ~~attach~~ ✗, ~~wear~~ ✗ |
| Ablation: hybrid with Florence short caption (no detailed) | 0.00 | ski, pair, person, ~~climb~~ ✗, ~~rock~~ ✗, ~~ice~~ ✗, ~~footwear~~ ✗, ~~pole~~ ✗, ~~axis~~ ✗ |
| Hybrid: captioner ∪ VLM, CLIP re-ranked | 0.00 | ski, ~~climb~~ ✗, person, ~~backpack~~ ✗, ~~ground~~ ✗, ~~snowboard~~ ✗, ~~cliff~~ ✗, ~~rock~~ ✗, ~~attach~~ ✗, ~~wear~~ ✗ |
| Hybrid + learned re-ranker (top 10) | 0.00 | person, ~~climb~~ ✗, ski, pair, ~~rock~~ ✗, ~~ice~~ ✗, ~~ground~~ ✗, ~~wear~~ ✗, ~~pole~~ ✗, ~~hold~~ ✗ |
| Hybrid + learned re-ranker, adaptive length | 0.00 | person, ~~climb~~ ✗, ski, pair, ~~rock~~ ✗ |

## 13. Image 356428 (failure: lowest hybrid_learned_adaptive F1@10)

![356428](http://images.cocodataset.org/val2017/000000356428.jpg)

**Human captions:**

- A couple of people walking through a market filled with food.
- An open street market selling fruits and goods.
- A vendor standing behind a stall of various foods.
- People walking in front of an outdoor fruit market.
- The people are walking down the aisles at the super market.

**Ground truth (>= 2 captions):** food, fruit, market, people, walk

**BLIP caption:** a bunch of bananas

**Florence-2 objects:** banana, footwear, man

**Florence-2 detailed caption:** The image shows a man standing in front of a display of bananas at a market. The display is made of glass and has a price tag attached to it. The bananas are arranged in rows and are of different sizes and colors. The man is wearing a blue t-shirt and a baseball cap. He is looking at the bananas with a smile on his face. In the background, there are other vendors and people walking around. The market appears to be bustling with activity.

**Florence-2 short caption:** A man standing in front of a display case filled with bananas.

| Method | F1@10 | Keywords (ranked) |
|---|---|---|
| Captioner: BLIP + TF-IDF unigram (original code) | 0.00 | ~~banana~~ ✗, ~~bunch~~ ✗ |
| Captioner: BLIP + TF-IDF uni+bigram (original code) | 0.00 | ~~bunch banana~~ ✗, ~~banana~~ ✗, ~~bunch~~ ✗ |
| Captioner: BLIP + KeyBERT | 0.00 | ~~banana~~ ✗, ~~bunch~~ ✗ |
| VLM only: Florence-2 (objects + detailed caption) | 0.13 | ~~man~~ ✗, ~~banana~~ ✗, ~~footwear~~ ✗, ~~image~~ ✗, stand, ~~display~~ ✗, **market** ✓, ~~glass~~ ✗, ~~price~~ ✗, ~~tag~~ ✗ |
| CLIP zero-shot (1,000-word vocabulary) | 0.27 | stall, vendor, ~~bakery~~ ✗, ~~pastry~~ ✗, **market** ✓, ~~snack~~ ✗, **food** ✓, ~~pile~~ ✗, ~~display~~ ✗, ~~sale~~ ✗ |
| Ablation: hybrid without CLIP re-ranking | 0.13 | ~~banana~~ ✗, ~~man~~ ✗, ~~bunch~~ ✗, ~~image~~ ✗, ~~footwear~~ ✗, stand, ~~display~~ ✗, **market** ✓, ~~glass~~ ✗, ~~price~~ ✗ |
| Ablation: captioner candidates + CLIP re-rank | 0.00 | ~~banana~~ ✗, ~~bunch~~ ✗ |
| Ablation: VLM candidates + CLIP re-rank | 0.13 | ~~banana~~ ✗, vendor, ~~man~~ ✗, **market** ✓, ~~display~~ ✗, stand, ~~attach~~ ✗, ~~arrange~~ ✗, ~~activity~~ ✗, ~~appear~~ ✗ |
| Ablation: hybrid with Florence short caption (no detailed) | 0.00 | ~~banana~~ ✗, ~~man~~ ✗, ~~display~~ ✗, stand, ~~footwear~~ ✗, ~~bunch~~ ✗, fill, ~~case~~ ✗ |
| Hybrid: captioner ∪ VLM, CLIP re-ranked | 0.13 | ~~banana~~ ✗, vendor, ~~man~~ ✗, **market** ✓, ~~display~~ ✗, stand, ~~attach~~ ✗, ~~arrange~~ ✗, ~~activity~~ ✗, ~~appear~~ ✗ |
| Hybrid + learned re-ranker (top 10) | 0.13 | ~~banana~~ ✗, stand, ~~man~~ ✗, ~~display~~ ✗, fill, **market** ✓, vendor, ~~image~~ ✗, ~~bunch~~ ✗, ~~attach~~ ✗ |
| Hybrid + learned re-ranker, adaptive length | 0.00 | ~~banana~~ ✗, stand, ~~man~~ ✗, ~~display~~ ✗ |

## 14. Image 49060 (hallucination: highest hybrid_learned_adaptive hallucination rate)

![49060](http://images.cocodataset.org/val2017/000000049060.jpg)

**Human captions:**

- A train sitting next to a loading platform with people standing on it.
- A train that has people standing outside of it.
- a old train that is on a track with people next to it
- Some people are standing next to an old steam locomotive.
- Four people standing outside of a steam train.

**Ground truth (>= 2 captions):** old, people, stand, steam, train

**BLIP caption:** a black and white photo of an old train

**Florence-2 objects:** train

**Florence-2 detailed caption:** The image is a black and white photograph of a steam locomotive at a train station. The locomotive is numbered 63771 and is pulling a passenger train. The train is on the tracks and there are several people standing on the platform, waiting to board the train. In the background, there are buildings and trees, indicating that the station is located in a rural area. The sky is overcast and the overall mood of the image is somber.

**Florence-2 short caption:** A black and white photo of a train pulling into a station.

| Method | F1@10 | Keywords (ranked) |
|---|---|---|
| Captioner: BLIP + TF-IDF unigram (original code) | 0.27 | **train** ✓, ~~photo~~ ✗, **old** ✓, ~~black~~ ✗, ~~white~~ ✗ |
| Captioner: BLIP + TF-IDF uni+bigram (original code) | 0.34 | ~~photo old~~ ✗, **old train** ✓, ~~white photo~~ ✗, ~~black white~~ ✗, **train** ✓, ~~photo~~ ✗, **old** ✓, ~~black~~ ✗, ~~white~~ ✗ |
| Captioner: BLIP + KeyBERT | 0.27 | **train** ✓, ~~photo~~ ✗, ~~black~~ ✗, **old** ✓, ~~white~~ ✗ |
| VLM only: Florence-2 (objects + detailed caption) | 0.27 | **train** ✓, ~~image~~ ✗, ~~black~~ ✗, ~~white~~ ✗, ~~photograph~~ ✗, **steam** ✓, locomotive, ~~station~~ ✗, ~~number~~ ✗, ~~pull~~ ✗ |
| CLIP zero-shot (1,000-word vocabulary) | 0.27 | ~~railway~~ ✗, ~~engine~~ ✗, **train** ✓, ~~railroad~~ ✗, ~~carriage~~ ✗, track, ~~transit~~ ✗, ~~freight~~ ✗, **old** ✓, ~~rail~~ ✗ |
| Ablation: hybrid without CLIP re-ranking | 0.40 | **train** ✓, ~~black~~ ✗, ~~white~~ ✗, ~~image~~ ✗, ~~photo~~ ✗, **old** ✓, ~~photograph~~ ✗, **steam** ✓, locomotive, ~~station~~ ✗ |
| Ablation: captioner candidates + CLIP re-rank | 0.27 | **train** ✓, **old** ✓, ~~black~~ ✗, ~~white~~ ✗, ~~photo~~ ✗ |
| Ablation: VLM candidates + CLIP re-rank | 0.27 | **train** ✓, locomotive, **steam** ✓, track, platform, ~~station~~ ✗, ~~pull~~ ✗, ~~build~~ ✗, ~~background~~ ✗, ~~number~~ ✗ |
| Ablation: hybrid with Florence short caption (no detailed) | 0.27 | **train** ✓, ~~black~~ ✗, ~~white~~ ✗, ~~photo~~ ✗, **old** ✓, ~~station~~ ✗, ~~pull~~ ✗ |
| Hybrid: captioner ∪ VLM, CLIP re-ranked | 0.40 | **train** ✓, locomotive, ~~black~~ ✗, ~~white~~ ✗, **steam** ✓, track, **old** ✓, platform, ~~station~~ ✗, ~~pull~~ ✗ |
| Hybrid + learned re-ranker (top 10) | 0.53 | **train** ✓, ~~white~~ ✗, ~~black~~ ✗, ~~station~~ ✗, ~~pull~~ ✗, ~~photo~~ ✗, track, **old** ✓, **steam** ✓, **stand** ✓ |
| Hybrid + learned re-ranker, adaptive length | 0.13 | **train** ✓, ~~white~~ ✗, ~~black~~ ✗, ~~station~~ ✗, ~~pull~~ ✗, ~~photo~~ ✗ |

## 15. Image 154431 (hallucination: highest hybrid_learned_adaptive hallucination rate)

![154431](http://images.cocodataset.org/val2017/000000154431.jpg)

**Human captions:**

- A view of a TV and a statue laying on the ground, next to a window.
- a statue of a bodt stting on a cart with wheels
- There is a statue of a body in the room.
- A black sculpture of a torso is on the floor next to a TV.
- A living room with TV and entertainment center beside a sculpture of a torso.

**Ground truth (>= 2 captions):** room, sculpture, statue, torso, tv

**BLIP caption:** a television sitting on top of a wooden stand

**Florence-2 objects:** book, statue (sculpture), television

**Florence-2 detailed caption:** The image shows a modern living room with a large flat-screen TV mounted on a wooden entertainment center. The entertainment center has multiple shelves and drawers for storage. On the left side of the entertainment center, there are several decorative items such as a vase, a lamp, and a figurine. In the center of the room, there is a black sculpture of a mannequin on a small wooden cart. The floor is made of light-colored tiles, and the walls are painted in a light beige color. Through the large window on the right side, we can see a garden with trees and plants.

**Florence-2 short caption:** A flat screen television sitting on top of a wooden entertainment center.

| Method | F1@10 | Keywords (ranked) |
|---|---|---|
| Captioner: BLIP + TF-IDF unigram (original code) | 0.00 | ~~television~~ ✗, ~~stand~~ ✗, ~~wooden~~ ✗, ~~sit~~ ✗ |
| Captioner: BLIP + TF-IDF uni+bigram (original code) | 0.00 | ~~television sitting~~ ✗, ~~sit wooden~~ ✗, ~~television~~ ✗, ~~stand~~ ✗, ~~wooden~~ ✗, ~~sit~~ ✗ |
| Captioner: BLIP + KeyBERT | 0.00 | ~~television~~ ✗, ~~stand~~ ✗, ~~sit~~ ✗, ~~wooden~~ ✗ |
| VLM only: Florence-2 (objects + detailed caption) | 0.30 | ~~television~~ ✗, **statue sculpture** ✓, ~~book~~ ✗, ~~image~~ ✗, ~~modern~~ ✗, ~~live~~ ✗, **room** ✓, ~~large~~ ✗, ~~flat~~ ✗, ~~screen~~ ✗ |
| CLIP zero-shot (1,000-word vocabulary) | 0.13 | **tv** ✓, ~~television~~ ✗, ~~video~~ ✗, ~~furniture~~ ✗, ~~apartment~~ ✗, ~~object~~ ✗, ~~monitor~~ ✗, ~~remote~~ ✗, ~~lounge~~ ✗, ~~wii~~ ✗ |
| Ablation: hybrid without CLIP re-ranking | 0.30 | ~~television~~ ✗, ~~wooden~~ ✗, ~~image~~ ✗, ~~modern~~ ✗, ~~sit~~ ✗, **statue sculpture** ✓, ~~book~~ ✗, ~~live~~ ✗, **room** ✓, ~~stand~~ ✗ |
| Ablation: captioner candidates + CLIP re-rank | 0.00 | ~~television~~ ✗, ~~stand~~ ✗, ~~wooden~~ ✗, ~~sit~~ ✗ |
| Ablation: VLM candidates + CLIP re-rank | 0.40 | **tv** ✓, ~~television~~ ✗, ~~screen~~ ✗, ~~vase~~ ✗, ~~item~~ ✗, ~~figurine~~ ✗, **room** ✓, ~~decorative~~ ✗, **sculpture** ✓, ~~mannequin~~ ✗ |
| Ablation: hybrid with Florence short caption (no detailed) | 0.16 | ~~television~~ ✗, ~~wooden~~ ✗, ~~sit~~ ✗, ~~screen~~ ✗, ~~stand~~ ✗, entertainment, **statue sculpture** ✓, center, ~~flat~~ ✗, ~~book~~ ✗ |
| Hybrid: captioner ∪ VLM, CLIP re-ranked | 0.40 | ~~television~~ ✗, ~~wooden~~ ✗, **tv** ✓, ~~screen~~ ✗, ~~vase~~ ✗, ~~item~~ ✗, ~~figurine~~ ✗, **room** ✓, ~~decorative~~ ✗, **sculpture** ✓ |
| Hybrid + learned re-ranker (top 10) | 0.27 | ~~television~~ ✗, ~~sit~~ ✗, ~~wooden~~ ✗, ~~screen~~ ✗, ~~stand~~ ✗, **tv** ✓, **room** ✓, entertainment, ~~image~~ ✗, center |
| Hybrid + learned re-ranker, adaptive length | 0.13 | ~~television~~ ✗, ~~sit~~ ✗, ~~wooden~~ ✗, ~~screen~~ ✗, ~~stand~~ ✗, **tv** ✓ |

## 16. Image 125952 (hallucination: highest hybrid_learned_adaptive hallucination rate)

![125952](http://images.cocodataset.org/val2017/000000125952.jpg)

**Human captions:**

- A piece of luggage is ready to go with cold wear on top for quick usage.
- A luggage for travel is stuffed with a down jacket.
- A piece of luggage sitting on the outside of a white building.
- A carry on rolling luggage with stuff bursting out the top.
- A wheel along back pack with a jacket strapped to the top

**Ground truth (>= 2 captions):** jacket, luggage, piece, stuff

**BLIP caption:** a suitcase with a bag on top of it

**Florence-2 objects:** suitcase, tag

**Florence-2 detailed caption:** The image shows a black suitcase with a purple handle and wheels. The suitcase is sitting on a concrete surface with a beige wall in the background. On top of the suitcase, there is a pile of green clothes, including a green jacket and a black duffel bag. There is also a small white tag attached to the bag with a green tag.

**Florence-2 short caption:** A black suitcase with a green jacket on top of it.

| Method | F1@10 | Keywords (ranked) |
|---|---|---|
| Captioner: BLIP + TF-IDF unigram (original code) | 0.00 | ~~suitcase~~ ✗, ~~bag~~ ✗ |
| Captioner: BLIP + TF-IDF uni+bigram (original code) | 0.00 | ~~suitcase~~ ✗, ~~bag~~ ✗ |
| Captioner: BLIP + KeyBERT | 0.00 | ~~suitcase~~ ✗, ~~bag~~ ✗ |
| VLM only: Florence-2 (objects + detailed caption) | 0.00 | ~~suitcase~~ ✗, ~~tag~~ ✗, ~~image~~ ✗, ~~black~~ ✗, ~~purple~~ ✗, ~~handle~~ ✗, wheel, sit, ~~concrete~~ ✗, ~~surface~~ ✗ |
| CLIP zero-shot (1,000-word vocabulary) | 0.14 | ~~backpack~~ ✗, **luggage** ✓, ~~bag~~ ✗, ~~equipment~~ ✗, travel, ready, ~~suitcase~~ ✗, ~~prepare~~ ✗, ~~guide~~ ✗, ~~gear~~ ✗ |
| Ablation: hybrid without CLIP re-ranking | 0.00 | ~~suitcase~~ ✗, ~~bag~~ ✗, ~~tag~~ ✗, ~~image~~ ✗, ~~black~~ ✗, ~~purple~~ ✗, ~~handle~~ ✗, wheel, sit, ~~concrete~~ ✗ |
| Ablation: captioner candidates + CLIP re-rank | 0.00 | ~~bag~~ ✗, ~~suitcase~~ ✗ |
| Ablation: VLM candidates + CLIP re-rank | 0.14 | ~~suitcase~~ ✗, ~~tag~~ ✗, ~~bag~~ ✗, ~~duffel~~ ✗, **jacket** ✓, ~~clothe~~ ✗, ~~attach~~ ✗, ~~include~~ ✗, ~~green~~ ✗, ~~image~~ ✗ |
| Ablation: hybrid with Florence short caption (no detailed) | 0.14 | ~~suitcase~~ ✗, ~~bag~~ ✗, **jacket** ✓, ~~green~~ ✗, ~~tag~~ ✗, ~~black~~ ✗ |
| Hybrid: captioner ∪ VLM, CLIP re-ranked | 0.14 | ~~suitcase~~ ✗, ~~bag~~ ✗, ~~tag~~ ✗, ~~duffel~~ ✗, **jacket** ✓, ~~clothe~~ ✗, ~~attach~~ ✗, ~~include~~ ✗, ~~green~~ ✗, ~~image~~ ✗ |
| Hybrid + learned re-ranker (top 10) | 0.14 | ~~suitcase~~ ✗, ~~bag~~ ✗, **jacket** ✓, ~~green~~ ✗, ~~black~~ ✗, sit, ~~image~~ ✗, ~~tag~~ ✗, ~~background~~ ✗, ~~attach~~ ✗ |
| Hybrid + learned re-ranker, adaptive length | 0.14 | ~~suitcase~~ ✗, ~~bag~~ ✗, **jacket** ✓, ~~green~~ ✗, ~~black~~ ✗ |

## 17. Image 314182 (hallucination: highest hybrid_learned_adaptive hallucination rate)

![314182](http://images.cocodataset.org/val2017/000000314182.jpg)

**Human captions:**

- Four bowls of different eatables are kept on the slab.
- Four bowls of snacks: crackers, broccoli and carrots, nuts and dip
- An assortment of crackers, dip and veggies sitting on a white counter.
- Four bowls of snacks of vegetables and crackers.
- a close up of a bowl with vegetables with broccolli

**Ground truth (>= 2 captions):** bowl, cracker, dip, snack, vegetable

**BLIP caption:** a bowl of dips

**Florence-2 objects:** bowl, broccoli, carrot, kitchen & dining room table, sandwich

**Florence-2 detailed caption:** The image shows three bowls of food on a white countertop. The first bowl on the left is filled with crackers, the second bowl is empty, and the third bowl is filled to the brim with broccoli, carrots, and other vegetables. In the center of the image, there is a small bowl of white dip. The dip appears to be creamy and has a smooth texture. The background is blurred, but it seems to be a kitchen countertop with a white tile backsplash.

**Florence-2 short caption:** A table topped with bowls filled with different types of food.

| Method | F1@10 | Keywords (ranked) |
|---|---|---|
| Captioner: BLIP + TF-IDF unigram (original code) | 0.27 | **dip** ✓, **bowl** ✓ |
| Captioner: BLIP + TF-IDF uni+bigram (original code) | 0.27 | **dip** ✓, **bowl** ✓ |
| Captioner: BLIP + KeyBERT | 0.27 | **dip** ✓, **bowl** ✓ |
| VLM only: Florence-2 (objects + detailed caption) | 0.13 | ~~kitchen dining room table~~ ✗, **bowl** ✓, broccoli, carrot, ~~sandwich~~ ✗, ~~image~~ ✗, ~~food~~ ✗, white, ~~countertop~~ ✗, ~~leave~~ ✗ |
| CLIP zero-shot (1,000-word vocabulary) | 0.13 | assortment, ~~spread~~ ✗, ~~ingredient~~ ✗, **snack** ✓, ~~food~~ ✗, ~~mix~~ ✗, ~~meal~~ ✗, ~~mixed~~ ✗, ~~feed~~ ✗, ~~platter~~ ✗ |
| Ablation: hybrid without CLIP re-ranking | 0.27 | **bowl** ✓, **dip** ✓, broccoli, carrot, ~~image~~ ✗, ~~kitchen dining room table~~ ✗, ~~food~~ ✗, white, ~~countertop~~ ✗, ~~sandwich~~ ✗ |
| Ablation: captioner candidates + CLIP re-rank | 0.27 | **dip** ✓, **bowl** ✓ |
| Ablation: VLM candidates + CLIP re-rank | 0.40 | **bowl** ✓, carrot, broccoli, ~~food~~ ✗, **dip** ✓, ~~countertop~~ ✗, **vegetable** ✓, white, ~~creamy~~ ✗, ~~fill~~ ✗ |
| Ablation: hybrid with Florence short caption (no detailed) | 0.27 | **bowl** ✓, ~~food~~ ✗, **dip** ✓, ~~fill~~ ✗, carrot, ~~sandwich~~ ✗, ~~table~~ ✗, broccoli, ~~kitchen dining room table~~ ✗, different |
| Hybrid: captioner ∪ VLM, CLIP re-ranked | 0.40 | **bowl** ✓, **dip** ✓, carrot, broccoli, ~~food~~ ✗, ~~countertop~~ ✗, **vegetable** ✓, white, ~~creamy~~ ✗, ~~fill~~ ✗ |
| Hybrid + learned re-ranker (top 10) | 0.40 | **bowl** ✓, ~~food~~ ✗, ~~fill~~ ✗, ~~table~~ ✗, ~~kitchen dining room table~~ ✗, **dip** ✓, carrot, broccoli, **vegetable** ✓, white |
| Hybrid + learned re-ranker, adaptive length | 0.13 | **bowl** ✓, ~~food~~ ✗, ~~fill~~ ✗, ~~table~~ ✗, ~~kitchen dining room table~~ ✗ |

## 18. Image 370270 (hallucination: highest hybrid_learned_adaptive hallucination rate)

![370270](http://images.cocodataset.org/val2017/000000370270.jpg)

**Human captions:**

- a person hitting a ball with a stick in a office.
- some Asian women are playing baseball in a store
- A woman with a stick hitting something red and blurry in the air indoors.
- A young woman is swinging at an object indoors.
- A women is playing stick ball between counters.

**Ground truth (>= 2 captions):** ball, hit, indoor, play, stick, woman

**BLIP caption:** a group of people playing a game in a room

**Florence-2 objects:** baseball bat, baseball glove, box, button, camera, coffee cup, drawer, person, sink, watch

**Florence-2 detailed caption:** The image shows a group of three people in a kitchen. On the left side of the image, there is a man taking a photo of the three people. He is wearing a white t-shirt with a graphic design on it and is standing in front of a yellow countertop. In the center, there are two women, one wearing a black shirt and the other wearing a gray shirt. The woman in the gray shirt is holding a baseball bat and appears to be in the middle of throwing the ball. The other two women are standing behind the countertop, watching the game. The kitchen has wooden cabinets and shelves with various

**Florence-2 short caption:** A group of people playing a game of baseball in a kitchen.

| Method | F1@10 | Keywords (ranked) |
|---|---|---|
| Captioner: BLIP + TF-IDF unigram (original code) | 0.12 | ~~game~~ ✗, ~~room~~ ✗, **play** ✓, ~~group~~ ✗, ~~people~~ ✗ |
| Captioner: BLIP + TF-IDF uni+bigram (original code) | 0.12 | ~~game room~~ ✗, ~~people play~~ ✗, ~~play game~~ ✗, ~~game~~ ✗, ~~group people~~ ✗, ~~room~~ ✗, **play** ✓, ~~group~~ ✗, ~~people~~ ✗ |
| Captioner: BLIP + KeyBERT | 0.12 | ~~room~~ ✗, ~~group~~ ✗, ~~game~~ ✗, **play** ✓, ~~people~~ ✗ |
| VLM only: Florence-2 (objects + detailed caption) | 0.00 | person, ~~baseball bat~~ ✗, ~~drawer~~ ✗, ~~box~~ ✗, ~~baseball glove~~ ✗, ~~coffee cup~~ ✗, ~~sink~~ ✗, ~~camera~~ ✗, ~~watch~~ ✗, ~~button~~ ✗ |
| CLIP zero-shot (1,000-word vocabulary) | 0.25 | **playing** ✓, ~~practice~~ ✗, ~~throw~~ ✗, play, ~~interactive~~ ✗, ~~action~~ ✗, ~~motion~~ ✗, ~~competition~~ ✗, **ball** ✓, ~~fun~~ ✗ |
| Ablation: hybrid without CLIP re-ranking | 0.12 | ~~group~~ ✗, ~~people~~ ✗, ~~game~~ ✗, ~~watch~~ ✗, ~~image~~ ✗, person, ~~baseball bat~~ ✗, ~~drawer~~ ✗, **play** ✓, ~~box~~ ✗ |
| Ablation: captioner candidates + CLIP re-rank | 0.12 | **play** ✓, ~~game~~ ✗, ~~group~~ ✗, ~~people~~ ✗, ~~room~~ ✗ |
| Ablation: VLM candidates + CLIP re-rank | 0.12 | ~~throw~~ ✗, **ball** ✓, ~~game~~ ✗, ~~watch~~ ✗, ~~group~~ ✗, ~~appear~~ ✗, ~~image~~ ✗, ~~center~~ ✗, ~~middle~~ ✗, ~~people~~ ✗ |
| Ablation: hybrid with Florence short caption (no detailed) | 0.12 | **play** ✓, ~~game~~ ✗, ~~group~~ ✗, ~~people~~ ✗, ~~room~~ ✗, ~~baseball bat~~ ✗, ~~kitchen~~ ✗, ~~camera~~ ✗, person, baseball |
| Hybrid: captioner ∪ VLM, CLIP re-ranked | 0.25 | ~~game~~ ✗, ~~group~~ ✗, ~~people~~ ✗, ~~throw~~ ✗, **play** ✓, **ball** ✓, ~~watch~~ ✗, ~~appear~~ ✗, ~~image~~ ✗, ~~center~~ ✗ |
| Hybrid + learned re-ranker (top 10) | 0.25 | ~~group~~ ✗, **play** ✓, ~~game~~ ✗, ~~people~~ ✗, ~~kitchen~~ ✗, baseball, **ball** ✓, ~~throw~~ ✗, ~~room~~ ✗, ~~image~~ ✗ |
| Hybrid + learned re-ranker, adaptive length | 0.12 | ~~group~~ ✗, **play** ✓, ~~game~~ ✗, ~~people~~ ✗, ~~kitchen~~ ✗ |

## 19. Image 450075 (hallucination: highest hybrid_learned_adaptive hallucination rate)

![450075](http://images.cocodataset.org/val2017/000000450075.jpg)

**Human captions:**

- A person helping a woman put on a tie.
- A woman helping another woman with her tie.
- A person is tying a tie around a girls .neck.
- A woman that is tying a tie onto another woman.
- A woman is getting her tie adjusted in the city.

**Ground truth (>= 2 captions):** help, person, tie, woman

**BLIP caption:** a woman wearing a white shirt

**Florence-2 objects:** human face, woman

**Florence-2 detailed caption:** The image shows two women standing in front of a colorful mural. The woman on the left is wearing a white blouse and has red hair. She is looking down at the other woman with a serious expression on her face. On the right side of the image, there is another woman with red hair, wearing a sleeveless white dress. She appears to be helping the woman with her hair. In the background, there are trees and a wooden door with an exit sign.

**Florence-2 short caption:** A woman in a white shirt is getting her hair done.

| Method | F1@10 | Keywords (ranked) |
|---|---|---|
| Captioner: BLIP + TF-IDF unigram (original code) | 0.14 | ~~shirt~~ ✗, ~~wear~~ ✗, **woman** ✓, ~~white~~ ✗ |
| Captioner: BLIP + TF-IDF uni+bigram (original code) | 0.14 | ~~wear white~~ ✗, ~~white shirt~~ ✗, ~~woman wear~~ ✗, ~~shirt~~ ✗, ~~wear~~ ✗, **woman** ✓, ~~white~~ ✗ |
| Captioner: BLIP + KeyBERT | 0.14 | **woman** ✓, ~~white~~ ✗, ~~shirt~~ ✗, ~~wear~~ ✗ |
| VLM only: Florence-2 (objects + detailed caption) | 0.14 | **woman** ✓, ~~human face~~ ✗, ~~image~~ ✗, ~~stand~~ ✗, ~~colorful~~ ✗, ~~mural~~ ✗, ~~leave~~ ✗, ~~wear~~ ✗, ~~white~~ ✗, ~~blouse~~ ✗ |
| CLIP zero-shot (1,000-word vocabulary) | 0.14 | ~~video~~ ✗, ~~costume~~ ✗, ~~painting~~ ✗, ~~couple~~ ✗, ~~operate~~ ✗, ~~pair~~ ✗, ~~work~~ ✗, **help** ✓, ~~play~~ ✗, ~~bride~~ ✗ |
| Ablation: hybrid without CLIP re-ranking | 0.14 | **woman** ✓, ~~wear~~ ✗, ~~white~~ ✗, ~~image~~ ✗, ~~human face~~ ✗, ~~stand~~ ✗, ~~colorful~~ ✗, ~~shirt~~ ✗, ~~mural~~ ✗, ~~leave~~ ✗ |
| Ablation: captioner candidates + CLIP re-rank | 0.14 | **woman** ✓, ~~wear~~ ✗, ~~white~~ ✗, ~~shirt~~ ✗ |
| Ablation: VLM candidates + CLIP re-rank | 0.29 | **woman** ✓, ~~blouse~~ ✗, **help** ✓, ~~expression~~ ✗, ~~background~~ ✗, ~~appear~~ ✗, ~~red~~ ✗, ~~image~~ ✗, ~~hair~~ ✗, ~~look~~ ✗ |
| Ablation: hybrid with Florence short caption (no detailed) | 0.14 | **woman** ✓, ~~white~~ ✗, ~~shirt~~ ✗, ~~hair~~ ✗, ~~wear~~ ✗, ~~human face~~ ✗ |
| Hybrid: captioner ∪ VLM, CLIP re-ranked | 0.29 | **woman** ✓, ~~wear~~ ✗, ~~white~~ ✗, ~~blouse~~ ✗, **help** ✓, ~~expression~~ ✗, ~~background~~ ✗, ~~appear~~ ✗, ~~red~~ ✗, ~~image~~ ✗ |
| Hybrid + learned re-ranker (top 10) | 0.29 | **woman** ✓, ~~white~~ ✗, ~~shirt~~ ✗, ~~hair~~ ✗, ~~wear~~ ✗, ~~image~~ ✗, ~~look~~ ✗, ~~background~~ ✗, ~~stand~~ ✗, **help** ✓ |
| Hybrid + learned re-ranker, adaptive length | 0.14 | **woman** ✓, ~~white~~ ✗, ~~shirt~~ ✗, ~~hair~~ ✗, ~~wear~~ ✗ |

## 20. Image 21503 (hallucination: highest hybrid_learned_adaptive hallucination rate)

![21503](http://images.cocodataset.org/val2017/000000021503.jpg)

**Human captions:**

- Crackers with spread on table with remote in background
- There is a plate filled with pastries next to a keyboard.
- Square pastries are assorted on a white platter.
- Plate of crackers with something spread on them next to a keyboard
- Crackers coated with spread, sitting on a plate, ready to eat.

**Ground truth (>= 2 captions):** cracker, keyboard, pastry, plate, spread

**BLIP caption:** a white plate topped with four pieces of pizza

**Florence-2 objects:** computer keyboard, computer mouse, kitchen & dining room table, sandwich

**Florence-2 detailed caption:** The image shows four square-shaped crackers on a white plate. The crackers are covered in a thick layer of white icing, which appears to be melted and bubbly. The icing is spread evenly across the top of the crackers, creating a smooth and glossy texture. The plate is sitting on a desk with a keyboard and a coffee cup in the background.

**Florence-2 short caption:** A white plate topped with four pieces of bread covered in icing.

| Method | F1@10 | Keywords (ranked) |
|---|---|---|
| Captioner: BLIP + TF-IDF unigram (original code) | 0.13 | ~~piece~~ ✗, ~~top~~ ✗, ~~pizza~~ ✗, **plate** ✓, white |
| Captioner: BLIP + TF-IDF uni+bigram (original code) | 0.13 | ~~top piece~~ ✗, ~~piece pizza~~ ✗, **plate top** ✓, ~~piece~~ ✗, ~~white plate~~ ✗, ~~top~~ ✗, ~~pizza~~ ✗, plate, white |
| Captioner: BLIP + KeyBERT | 0.13 | **plate** ✓, ~~pizza~~ ✗, ~~top~~ ✗, ~~piece~~ ✗, white |
| VLM only: Florence-2 (objects + detailed caption) | 0.27 | ~~kitchen dining room table~~ ✗, ~~sandwich~~ ✗, ~~computer keyboard~~ ✗, ~~computer mouse~~ ✗, ~~image~~ ✗, square, ~~shape~~ ✗, **cracker** ✓, white, **plate** ✓ |
| CLIP zero-shot (1,000-word vocabulary) | 0.27 | **pastry** ✓, ~~cheese~~ ✗, ~~crust~~ ✗, ~~sandwich~~ ✗, ~~homemade~~ ✗, ~~pizza~~ ✗, ~~pie~~ ✗, ~~sliced~~ ✗, ~~snack~~ ✗, **spread** ✓ |
| Ablation: hybrid without CLIP re-ranking | 0.13 | white, **plate** ✓, ~~image~~ ✗, ~~kitchen dining room table~~ ✗, ~~sandwich~~ ✗, square, ~~computer keyboard~~ ✗, ~~piece~~ ✗, ~~shape~~ ✗, ~~computer mouse~~ ✗ |
| Ablation: captioner candidates + CLIP re-rank | 0.13 | ~~pizza~~ ✗, **plate** ✓, white, ~~piece~~ ✗, ~~top~~ ✗ |
| Ablation: VLM candidates + CLIP re-rank | 0.40 | ~~sandwich~~ ✗, **spread** ✓, **plate** ✓, ~~layer~~ ✗, white, ~~create~~ ✗, ~~image~~ ✗, **cracker** ✓, ~~bubbly~~ ✗, ~~glossy~~ ✗ |
| Ablation: hybrid with Florence short caption (no detailed) | 0.13 | **plate** ✓, white, ~~piece~~ ✗, ~~sandwich~~ ✗, ~~pizza~~ ✗, ~~bread~~ ✗, ~~kitchen dining room table~~ ✗, ~~ice~~ ✗, ~~cover~~ ✗, ~~top~~ ✗ |
| Hybrid: captioner ∪ VLM, CLIP re-ranked | 0.40 | **plate** ✓, white, ~~sandwich~~ ✗, ~~pizza~~ ✗, **spread** ✓, ~~layer~~ ✗, ~~piece~~ ✗, ~~create~~ ✗, ~~image~~ ✗, **cracker** ✓ |
| Hybrid + learned re-ranker (top 10) | 0.13 | **plate** ✓, white, ~~piece~~ ✗, ~~pizza~~ ✗, ~~bread~~ ✗, ~~sandwich~~ ✗, ~~cover~~ ✗, ~~kitchen dining room table~~ ✗, ~~ice~~ ✗, ~~image~~ ✗ |
| Hybrid + learned re-ranker, adaptive length | 0.13 | **plate** ✓, white, ~~piece~~ ✗, ~~pizza~~ ✗, ~~bread~~ ✗, ~~sandwich~~ ✗, ~~cover~~ ✗, ~~kitchen dining room table~~ ✗ |
