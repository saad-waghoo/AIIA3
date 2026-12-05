# Qualitative examples (test set)

Legend: **bold ✓** = correct (supported by >= 2 captions); ~~strike ✗~~ = hallucinated (no caption mentions it); plain = mentioned by a caption but not supported.

Selection is automatic and reproducible: a third random, a third the hybrid's lowest F1@10, a third its highest hallucination rate.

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
| Hybrid (main): captioner ∪ VLM, CLIP re-ranked | 0.82 | **desk** ✓, **computer** ✓, **keyboard** ✓, **mouse** ✓, **monitor** ✓, apple, ~~trackpad~~ ✗, **computer keyboard** ✓, **computer mouse** ✓, ~~laptop~~ ✗ |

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

| Method | F1@10 | Keywords (ranked) |
|---|---|---|
| Captioner: BLIP + TF-IDF unigram (original code) | 0.29 | **blender** ✓, **counter** ✓, kitchen, ~~sit~~ ✗ |
| Captioner: BLIP + TF-IDF uni+bigram (original code) | 0.29 | ~~blender sit~~ ✗, counter kitchen, **blender** ✓, ~~sit counter~~ ✗, **counter** ✓, kitchen, ~~sit~~ ✗ |
| Captioner: BLIP + KeyBERT | 0.29 | kitchen, **blender** ✓, **counter** ✓, ~~sit~~ ✗ |
| VLM only: Florence-2 (objects + detailed caption) | 0.14 | **blender** ✓, ~~power plug socket~~ ✗, ~~image~~ ✗, kitchen, ~~countertop~~ ✗, ~~black~~ ✗, ~~silver~~ ✗, ~~color~~ ✗, ~~large~~ ✗, ~~glass~~ ✗ |
| CLIP zero-shot (1,000-word vocabulary) | 0.29 | **blender** ✓, ~~coffee~~ ✗, ~~stove~~ ✗, ~~appliance~~ ✗, ~~countertop~~ ✗, ~~homemade~~ ✗, ~~cutting~~ ✗, ~~juice~~ ✗, ~~machine~~ ✗, **counter** ✓ |
| Ablation: hybrid without CLIP re-ranking | 0.29 | **blender** ✓, kitchen, ~~image~~ ✗, ~~power plug socket~~ ✗, ~~sit~~ ✗, **counter** ✓, ~~countertop~~ ✗, ~~black~~ ✗, ~~silver~~ ✗, ~~color~~ ✗ |
| Ablation: captioner candidates + CLIP re-rank | 0.29 | **blender** ✓, **counter** ✓, kitchen, ~~sit~~ ✗ |
| Ablation: VLM candidates + CLIP re-rank | 0.14 | **blender** ✓, ~~coffee~~ ✗, ~~mixture~~ ✗, ~~countertop~~ ✗, fill, ~~brown~~ ✗, ~~ingredient~~ ✗, ~~plug~~ ✗, ~~large~~ ✗, kitchen |
| Hybrid (main): captioner ∪ VLM, CLIP re-ranked | 0.29 | **blender** ✓, kitchen, ~~coffee~~ ✗, ~~mixture~~ ✗, ~~countertop~~ ✗, **counter** ✓, fill, ~~brown~~ ✗, ~~ingredient~~ ✗, ~~plug~~ ✗ |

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

| Method | F1@10 | Keywords (ranked) |
|---|---|---|
| Captioner: BLIP + TF-IDF unigram (original code) | 0.31 | trick, doing, **skateboard** ✓, **man** ✓ |
| Captioner: BLIP + TF-IDF uni+bigram (original code) | 0.31 | **man** ✓, trick skateboard, trick, doing, **skateboard** ✓ |
| Captioner: BLIP + KeyBERT | 0.31 | **skateboard** ✓, trick, **man** ✓, doing |
| VLM only: Florence-2 (objects + detailed caption) | 0.15 | ~~person~~ ✗, **skateboard** ✓, ~~baseball cap~~ ✗, ~~sunglass~~ ✗, ~~image~~ ✗, ~~skateboarder~~ ✗, ~~mid~~ ✗, air, ~~perform~~ ✗, trick |
| CLIP zero-shot (1,000-word vocabulary) | 0.31 | skate, ~~skateboarder~~ ✗, **skateboard** ✓, ~~stunt~~ ✗, **jump** ✓, ~~rider~~ ✗, ~~flight~~ ✗, ~~flying~~ ✗, ~~ledge~~ ✗, ~~snowboarder~~ ✗ |
| Ablation: hybrid without CLIP re-ranking | 0.31 | **skateboard** ✓, trick, ~~image~~ ✗, **man** ✓, ~~person~~ ✗, ~~skateboarder~~ ✗, ~~baseball cap~~ ✗, ~~mid~~ ✗, air, ~~sunglass~~ ✗ |
| Ablation: captioner candidates + CLIP re-rank | 0.31 | **skateboard** ✓, trick, doing, **man** ✓ |
| Ablation: VLM candidates + CLIP re-rank | 0.31 | **skateboard** ✓, ~~skateboarder~~ ✗, **jump** ✓, ~~perform~~ ✗, air, trick, ~~wear~~ ✗, ~~background~~ ✗, ~~jean~~ ✗, ~~person~~ ✗ |
| Hybrid (main): captioner ∪ VLM, CLIP re-ranked | 0.31 | **skateboard** ✓, trick, ~~skateboarder~~ ✗, **jump** ✓, ~~perform~~ ✗, air, doing, ~~wear~~ ✗, ~~background~~ ✗, ~~jean~~ ✗ |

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

| Method | F1@10 | Keywords (ranked) |
|---|---|---|
| Captioner: BLIP + TF-IDF unigram (original code) | 0.40 | **kite** ✓, **fly** ✓, **man** ✓ |
| Captioner: BLIP + TF-IDF uni+bigram (original code) | 0.55 | **fly kite** ✓, **man fly** ✓, **kite** ✓, **fly** ✓, **man** ✓ |
| Captioner: BLIP + KeyBERT | 0.40 | **kite** ✓, **fly** ✓, **man** ✓ |
| VLM only: Florence-2 (objects + detailed caption) | 0.40 | **kite** ✓, ~~flag~~ ✗, car, ~~balloon~~ ✗, ~~image~~ ✗, ~~large~~ ✗, **open** ✓, **field** ✓, ~~group~~ ✗, ~~people~~ ✗ |
| CLIP zero-shot (1,000-word vocabulary) | 0.27 | **flying** ✓, ~~throw~~ ✗, ~~spectator~~ ✗, ~~event~~ ✗, ~~landing~~ ✗, **field** ✓, ~~playing~~ ✗, ~~stunt~~ ✗, ~~play~~ ✗, ~~setting~~ ✗ |
| Ablation: hybrid without CLIP re-ranking | 0.67 | **kite** ✓, **man** ✓, **fly** ✓, ~~image~~ ✗, ~~flag~~ ✗, ~~large~~ ✗, car, **open** ✓, ~~balloon~~ ✗, **field** ✓ |
| Ablation: captioner candidates + CLIP re-rank | 0.40 | **kite** ✓, **fly** ✓, **man** ✓ |
| Ablation: VLM candidates + CLIP re-rank | 0.40 | **kite** ✓, ~~festival~~ ✗, ~~balloon~~ ✗, ~~event~~ ✗, **field** ✓, ~~tent~~ ✗, ~~outdoor~~ ✗, ~~background~~ ✗, ~~foreground~~ ✗, **open** ✓ |
| Hybrid (main): captioner ∪ VLM, CLIP re-ranked | 0.53 | **kite** ✓, ~~festival~~ ✗, **fly** ✓, **man** ✓, ~~balloon~~ ✗, ~~event~~ ✗, **field** ✓, ~~tent~~ ✗, ~~outdoor~~ ✗, ~~background~~ ✗ |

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
| Hybrid (main): captioner ∪ VLM, CLIP re-ranked | 0.41 | **sign** ✓, **street** ✓, **street sign** ✓, green, ~~area~~ ✗, ~~site~~ ✗, ~~indicate~~ ✗, ~~middle~~ ✗, ~~locate~~ ✗, ~~cover~~ ✗ |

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

| Method | F1@10 | Keywords (ranked) |
|---|---|---|
| Captioner: BLIP + TF-IDF unigram (original code) | 0.37 | **talk** ✓, ~~cell~~ ✗, **woman** ✓, ~~table~~ ✗, **sit** ✓ |
| Captioner: BLIP + TF-IDF uni+bigram (original code) | 0.44 | ~~table talk~~ ✗, ~~talk cell~~ ✗, **talk** ✓, **woman sit** ✓, ~~cell~~ ✗, ~~sit table~~ ✗, **woman** ✓, ~~table~~ ✗, **sit** ✓ |
| Captioner: BLIP + KeyBERT | 0.37 | ~~cell~~ ✗, **woman** ✓, ~~table~~ ✗, **talk** ✓, **sit** ✓ |
| VLM only: Florence-2 (objects + detailed caption) | 0.25 | **woman** ✓, ~~human face~~ ✗, ~~image~~ ✗, ~~black~~ ✗, ~~white~~ ✗, ~~portrait~~ ✗, ~~young~~ ✗, **sit** ✓, ~~kitchen~~ ✗, hold |
| CLIP zero-shot (1,000-word vocabulary) | 0.12 | ~~pond~~ ✗, **woman** ✓, ~~striped~~ ✗, ~~girl~~ ✗, ~~jar~~ ✗, ~~jean~~ ✗, ~~sill~~ ✗, ~~friend~~ ✗, ~~person~~ ✗, ~~stove~~ ✗ |
| Ablation: hybrid without CLIP re-ranking | 0.37 | **woman** ✓, **sit** ✓, ~~image~~ ✗, ~~black~~ ✗, ~~human face~~ ✗, ~~table~~ ✗, ~~white~~ ✗, ~~portrait~~ ✗, **talk** ✓, ~~cell~~ ✗ |
| Ablation: captioner candidates + CLIP re-rank | 0.37 | **woman** ✓, **talk** ✓, **sit** ✓, ~~table~~ ✗, ~~cell~~ ✗ |
| Ablation: VLM candidates + CLIP re-rank | 0.12 | **woman** ✓, ~~contemplative~~ ✗, ~~expression~~ ✗, ~~somber~~ ✗, ~~face~~ ✗, ~~portrait~~ ✗, ~~young~~ ✗, ~~think~~ ✗, hold, look |
| Hybrid (main): captioner ∪ VLM, CLIP re-ranked | 0.25 | **woman** ✓, **sit** ✓, ~~contemplative~~ ✗, ~~expression~~ ✗, ~~somber~~ ✗, ~~face~~ ✗, ~~portrait~~ ✗, ~~young~~ ✗, ~~think~~ ✗, hold |

## 7. Image 36678 (failure: lowest hybrid F1@10)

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

| Method | F1@10 | Keywords (ranked) |
|---|---|---|
| Captioner: BLIP + TF-IDF unigram (original code) | 0.00 | cloudy, ~~sky~~ ✗ |
| Captioner: BLIP + TF-IDF uni+bigram (original code) | 0.00 | cloudy, ~~sky~~ ✗ |
| Captioner: BLIP + KeyBERT | 0.00 | cloudy, ~~sky~~ ✗ |
| VLM only: Florence-2 (objects + detailed caption) | 0.00 | ~~boat~~ ✗, ~~buoy~~ ✗, clock, ~~flag~~ ✗, ~~image~~ ✗, palace, large, ~~ornate~~ ✗, ~~build~~ ✗, ~~multiple~~ ✗ |
| CLIP zero-shot (1,000-word vocabulary) | 0.00 | background, ~~left~~ ✗, ~~home~~ ✗, ~~size~~ ✗, ~~center~~ ✗, ~~place~~ ✗, ~~ledge~~ ✗, ~~peel~~ ✗, ~~bridge~~ ✗, ~~bay~~ ✗ |
| Ablation: hybrid without CLIP re-ranking | 0.00 | ~~boat~~ ✗, ~~sky~~ ✗, cloudy, clock, ~~flag~~ ✗, ~~image~~ ✗, ~~buoy~~ ✗, palace, large, ~~ornate~~ ✗ |
| Ablation: captioner candidates + CLIP re-rank | 0.00 | cloudy, ~~sky~~ ✗ |
| Ablation: VLM candidates + CLIP re-rank | 0.00 | clock, ~~flag~~ ✗, ~~boat~~ ✗, ~~british~~ ✗, ~~spire~~ ✗, background, large, tower, palace, ~~right~~ ✗ |
| Hybrid (main): captioner ∪ VLM, CLIP re-ranked | 0.00 | clock, ~~flag~~ ✗, ~~boat~~ ✗, cloudy, ~~sky~~ ✗, ~~british~~ ✗, ~~spire~~ ✗, background, large, tower |

## 8. Image 129062 (failure: lowest hybrid F1@10)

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

| Method | F1@10 | Keywords (ranked) |
|---|---|---|
| Captioner: BLIP + TF-IDF unigram (original code) | 0.00 | meter, parking, ~~road~~ ✗, ~~sit~~ ✗ |
| Captioner: BLIP + TF-IDF uni+bigram (original code) | 0.00 | ~~meter sitting~~ ✗, meter, parking meter, ~~sit road~~ ✗, parking, ~~road~~ ✗, ~~sit~~ ✗ |
| Captioner: BLIP + KeyBERT | 0.00 | parking, meter, ~~road~~ ✗, ~~sit~~ ✗ |
| VLM only: Florence-2 (objects + detailed caption) | 0.18 | ~~umbrella~~ ✗, ~~window~~ ✗, ~~image~~ ✗, ~~exterior~~ ✗, restaurant, ~~red~~ ✗, ~~awning~~ ✗, ~~locate~~ ✗, **street** ✓, ~~corner~~ ✗ |
| CLIP zero-shot (1,000-word vocabulary) | 0.00 | restaurant, patio, ~~dining~~ ✗, ~~closed~~ ✗, bar, ~~overhead~~ ✗, outdoor, ~~grill~~ ✗, ~~cafe~~ ✗, ~~corner~~ ✗ |
| Ablation: hybrid without CLIP re-ranking | 0.00 | parking, ~~umbrella~~ ✗, meter, ~~window~~ ✗, ~~image~~ ✗, ~~exterior~~ ✗, restaurant, ~~sit~~ ✗, ~~red~~ ✗, ~~road~~ ✗ |
| Ablation: captioner candidates + CLIP re-rank | 0.00 | parking, ~~sit~~ ✗, meter, ~~road~~ ✗ |
| Ablation: VLM candidates + CLIP re-rank | 0.00 | ~~umbrella~~ ✗, ~~awning~~ ✗, ~~window~~ ✗, restaurant, ~~corner~~ ✗, ~~exterior~~ ✗, ~~entrance~~ ✗, ~~sidewalk~~ ✗, ~~visible~~ ✗, ~~foreground~~ ✗ |
| Hybrid (main): captioner ∪ VLM, CLIP re-ranked | 0.00 | ~~umbrella~~ ✗, parking, ~~awning~~ ✗, ~~window~~ ✗, restaurant, meter, ~~corner~~ ✗, ~~exterior~~ ✗, ~~entrance~~ ✗, ~~sidewalk~~ ✗ |

## 9. Image 308793 (failure: lowest hybrid F1@10)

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

| Method | F1@10 | Keywords (ranked) |
|---|---|---|
| Captioner: BLIP + TF-IDF unigram (original code) | 0.00 | ~~pole~~ ✗, ski, pair |
| Captioner: BLIP + TF-IDF uni+bigram (original code) | 0.00 | ~~ski pole~~ ✗, ~~pole~~ ✗, ski, pair |
| Captioner: BLIP + KeyBERT | 0.00 | ski, ~~pole~~ ✗, pair |
| VLM only: Florence-2 (objects + detailed caption) | 0.00 | person, ski, ~~footwear~~ ✗, ~~image~~ ✗, ~~climb~~ ✗, ~~rocky~~ ✗, ~~cliff~~ ✗, ~~wear~~ ✗, ~~red~~ ✗, ~~orange~~ ✗ |
| CLIP zero-shot (1,000-word vocabulary) | 0.13 | ~~climb~~ ✗, skiing, **skier** ✓, ~~boarding~~ ✗, ~~backpack~~ ✗, ~~snowboarder~~ ✗, ~~slide~~ ✗, ~~trail~~ ✗, ~~guide~~ ✗, ~~obstacle~~ ✗ |
| Ablation: hybrid without CLIP re-ranking | 0.00 | person, ski, ~~image~~ ✗, pair, ~~climb~~ ✗, ~~footwear~~ ✗, ~~pole~~ ✗, ~~rocky~~ ✗, ~~cliff~~ ✗, ~~wear~~ ✗ |
| Ablation: captioner candidates + CLIP re-rank | 0.00 | ski, pair, ~~pole~~ ✗ |
| Ablation: VLM candidates + CLIP re-rank | 0.00 | ~~climb~~ ✗, person, ~~backpack~~ ✗, ~~ground~~ ✗, ~~snowboard~~ ✗, ski, ~~cliff~~ ✗, ~~rock~~ ✗, ~~attach~~ ✗, ~~wear~~ ✗ |
| Hybrid (main): captioner ∪ VLM, CLIP re-ranked | 0.00 | ski, ~~climb~~ ✗, person, ~~backpack~~ ✗, ~~ground~~ ✗, ~~snowboard~~ ✗, ~~cliff~~ ✗, ~~rock~~ ✗, ~~attach~~ ✗, ~~wear~~ ✗ |

## 10. Image 475572 (failure: lowest hybrid F1@10)

![475572](http://images.cocodataset.org/val2017/000000475572.jpg)

**Human captions:**

- There are is a picture of a couple, a beany baby bear, and pot of grass on a mantle.
- A Beanie Baby beside a vintage photo of a man and a woman.
- Old fashioned black and white photo in gilded frame next to a teddy bear.
- a teddy bear, a potted plant and a portrait
- A cute little teddy bear on a mantle near a vintage photo.

**Ground truth (>= 2 captions):** mantle, photo, vintage

**BLIP caption:** a teddy bear sitting on a shelf next to a picture frame

**Florence-2 objects:** houseplant, person, teddy bear, vase

**Florence-2 detailed caption:** The image shows a black dresser with a potted plant on the left side and a framed picture on the right side. In the center of the dresser, there is a white teddy bear wearing a party hat with a red and blue ribbon tied around its neck. The bear has a small green tag attached to its chest with the word "JUNE" written on it. Next to the bear, there are two black and white photographs of three people. The background of the image is a beige wall.

| Method | F1@10 | Keywords (ranked) |
|---|---|---|
| Captioner: BLIP + TF-IDF unigram (original code) | 0.00 | frame, ~~shelf~~ ✗, teddy, bear, picture, ~~sit~~ ✗ |
| Captioner: BLIP + TF-IDF uni+bigram (original code) | 0.00 | ~~picture frame~~ ✗, ~~sit shelf~~ ✗, frame, ~~bear sit~~ ✗, ~~shelf~~ ✗, teddy bear, teddy, bear, picture, ~~sit~~ ✗ |
| Captioner: BLIP + KeyBERT | 0.00 | bear, teddy, ~~shelf~~ ✗, ~~sit~~ ✗, frame, picture |
| VLM only: Florence-2 (objects + detailed caption) | 0.00 | ~~houseplant~~ ✗, teddy bear, ~~person~~ ✗, ~~vase~~ ✗, ~~image~~ ✗, black, ~~dresser~~ ✗, pot, plant, ~~leave~~ ✗ |
| CLIP zero-shot (1,000-word vocabulary) | 0.00 | ~~decoration~~ ✗, ~~decorate~~ ✗, ~~decorative~~ ✗, couple, ~~pair~~ ✗, ~~doll~~ ✗, ~~attach~~ ✗, ~~display~~ ✗, ~~dresser~~ ✗, ~~antique~~ ✗ |
| Ablation: hybrid without CLIP re-ranking | 0.00 | picture, frame, bear, ~~houseplant~~ ✗, ~~image~~ ✗, ~~sit~~ ✗, black, ~~shelf~~ ✗, teddy bear, ~~dresser~~ ✗ |
| Ablation: captioner candidates + CLIP re-rank | 0.00 | teddy, frame, ~~shelf~~ ✗, ~~sit~~ ✗, picture, bear |
| Ablation: VLM candidates + CLIP re-rank | 0.00 | ~~attach~~ ✗, ~~dresser~~ ✗, frame, teddy bear, ~~photograph~~ ✗, ~~background~~ ✗, ~~houseplant~~ ✗, ~~image~~ ✗, ~~vase~~ ✗, ~~party~~ ✗ |
| Hybrid (main): captioner ∪ VLM, CLIP re-ranked | 0.00 | frame, picture, bear, ~~attach~~ ✗, ~~dresser~~ ✗, teddy, teddy bear, ~~photograph~~ ✗, ~~background~~ ✗, ~~shelf~~ ✗ |

## 11. Image 516871 (failure: lowest hybrid F1@10)

![516871](http://images.cocodataset.org/val2017/000000516871.jpg)

**Human captions:**

- Several fruits and veggies are ready to be eaten.
- A table with two black trays of food that include raspberries and broccoli.
- A bento box filled with sushi and vegetables.
- Broccoli, green beans and various other foods in a tray.
- Dishes filled with sushi, fruit, and vegetables on a table.

**Ground truth (>= 2 captions):** broccoli, fill, food, fruit, sushi, table, tray, vegetable

**BLIP caption:** a black container with food in it

**Florence-2 objects:** broccoli, green beans, tablecloth, tomato

**Florence-2 detailed caption:** The image shows a black bento box with a variety of food items inside. The box is placed on a blue and white checkered tablecloth. On the left side of the box, there is a small figurine of a person holding a plate of food. Next to the figurine, there are two small cupcakes with blackberries on top. The cupcakes are decorated with red and yellow frosting and have a cartoon character on them. 

The main focus of the image is a large portion of the bento, which is filled with green beans, cherry tomatoes, and pieces of meat. The meat

| Method | F1@10 | Keywords (ranked) |
|---|---|---|
| Captioner: BLIP + TF-IDF unigram (original code) | 0.11 | ~~container~~ ✗, **food** ✓, black |
| Captioner: BLIP + TF-IDF uni+bigram (original code) | 0.11 | ~~container food~~ ✗, ~~container~~ ✗, **food** ✓, black |
| Captioner: BLIP + KeyBERT | 0.11 | ~~container~~ ✗, **food** ✓, black |
| VLM only: Florence-2 (objects + detailed caption) | 0.22 | ~~tablecloth~~ ✗, **broccoli** ✓, green bean, ~~tomato~~ ✗, ~~image~~ ✗, black, ~~variety~~ ✗, **food** ✓, ~~item~~ ✗, box |
| CLIP zero-shot (1,000-word vocabulary) | 0.11 | ~~meal~~ ✗, ~~lunch~~ ✗, **food** ✓, ~~assortment~~ ✗, ~~picnic~~ ✗, ~~dinner~~ ✗, ~~garnish~~ ✗, ~~platter~~ ✗, ~~spread~~ ✗, ~~dining~~ ✗ |
| Ablation: hybrid without CLIP re-ranking | 0.22 | black, ~~tablecloth~~ ✗, **food** ✓, ~~tomato~~ ✗, ~~image~~ ✗, **broccoli** ✓, ~~container~~ ✗, green bean, ~~variety~~ ✗, ~~item~~ ✗ |
| Ablation: captioner candidates + CLIP re-rank | 0.11 | **food** ✓, ~~container~~ ✗, black |
| Ablation: VLM candidates + CLIP re-rank | 0.11 | ~~portion~~ ✗, ~~tablecloth~~ ✗, **food** ✓, ~~tomato~~ ✗, ~~plate~~ ✗, box, ~~variety~~ ✗, ~~decorate~~ ✗, ~~item~~ ✗, ~~piece~~ ✗ |
| Hybrid (main): captioner ∪ VLM, CLIP re-ranked | 0.11 | **food** ✓, ~~portion~~ ✗, ~~tablecloth~~ ✗, black, ~~tomato~~ ✗, ~~container~~ ✗, ~~plate~~ ✗, box, ~~variety~~ ✗, ~~decorate~~ ✗ |

## 12. Image 44195 (failure: lowest hybrid F1@10)

![44195](http://images.cocodataset.org/val2017/000000044195.jpg)

**Human captions:**

- A woman with a snowboard with a man standing next to her on a ski slope.
- Two people standing atop a snowy hill with snow boards in hand ready to head down the slope
- Two people are standing in the snow with a snow board.
- a person holding skis on a snowy surface
- A couple of people standing on top of  a snow covered slope.

**Ground truth (>= 2 captions):** board, people, ski, slope, snow, snowy, stand

**BLIP caption:** two snowboarders in the snow

**Florence-2 objects:** goggles, person, ski boot, snowboard, tag

**Florence-2 detailed caption:** The image shows two snowboarders standing on top of a snow-covered mountain. The person on the left is wearing a red jacket, black pants, and a green helmet with goggles. He is holding a black snowboard in his left hand and is looking up at the sky with a smile on his face. The other person is standing next to him, also holding a snowboard. The sky is blue and the sun is shining brightly in the top right corner of the image. In the background, there are mountains covered in snow and a rocky cliff on the right side.

| Method | F1@10 | Keywords (ranked) |
|---|---|---|
| Captioner: BLIP + TF-IDF unigram (original code) | 0.12 | ~~snowboarder~~ ✗, **snow** ✓ |
| Captioner: BLIP + TF-IDF uni+bigram (original code) | 0.12 | ~~snowboarder~~ ✗, **snow** ✓ |
| Captioner: BLIP + KeyBERT | 0.12 | ~~snowboarder~~ ✗, **snow** ✓ |
| VLM only: Florence-2 (objects + detailed caption) | 0.24 | person, snowboard, ~~ski boot~~ ✗, ~~goggle~~ ✗, ~~tag~~ ✗, ~~image~~ ✗, ~~snowboarder~~ ✗, **stand** ✓, **snow** ✓, cover |
| CLIP zero-shot (1,000-word vocabulary) | 0.12 | **skiing** ✓, snowboard, ~~skier~~ ✗, ~~snowboarder~~ ✗, ~~boarding~~ ✗, ~~guide~~ ✗, ~~climb~~ ✗, ~~video~~ ✗, ski, ~~prepare~~ ✗ |
| Ablation: hybrid without CLIP re-ranking | 0.24 | person, ~~snowboarder~~ ✗, **snow** ✓, snowboard, ~~goggle~~ ✗, ~~image~~ ✗, ~~ski boot~~ ✗, **stand** ✓, cover, ~~tag~~ ✗ |
| Ablation: captioner candidates + CLIP re-rank | 0.12 | ~~snowboarder~~ ✗, **snow** ✓ |
| Ablation: VLM candidates + CLIP re-rank | 0.00 | snowboard, ~~goggle~~ ✗, person, ~~snowboarder~~ ✗, ~~ski boot~~ ✗, ~~background~~ ✗, ~~mountain~~ ✗, cover, ~~helmet~~ ✗, ~~jacket~~ ✗ |
| Hybrid (main): captioner ∪ VLM, CLIP re-ranked | 0.12 | snowboard, ~~snowboarder~~ ✗, ~~goggle~~ ✗, **snow** ✓, person, ~~ski boot~~ ✗, ~~background~~ ✗, ~~mountain~~ ✗, cover, ~~helmet~~ ✗ |

## 13. Image 11051 (failure: lowest hybrid F1@10)

![11051](http://images.cocodataset.org/val2017/000000011051.jpg)

**Human captions:**

- Girl looks back as she fixes flower on boy's suit
- A girl puts a flower on the lapel of a boys coat.
- A young girl wearing a formal dress, and young man in a tie.
- A woman pinning a flower onto a man's blazer.
- A girl pins a bouttoniere on the lapel of her date.

**Ground truth (>= 2 captions):** boy, flower, girl, lapel, man, pin

**BLIP caption:** a woman in a black dress and a man in a black suit

**Florence-2 objects:** fancy dress, human face, man, tie, woman

**Florence-2 detailed caption:** The image shows a young man and a young woman standing in a room with a white wall in the background. The man is wearing a black tuxedo with a beige tie and has long dark hair. He is smiling and looking at the woman with a slight smile on his face. The woman is also smiling and holding a small white rose in her hand. She is also wearing a strapless black dress with a pink sash around her waist. Both of them appear to be happy and enjoying each other's company.

| Method | F1@10 | Keywords (ranked) |
|---|---|---|
| Captioner: BLIP + TF-IDF unigram (original code) | 0.12 | dress, ~~black~~ ✗, suit, woman, **man** ✓ |
| Captioner: BLIP + TF-IDF uni+bigram (original code) | 0.12 | ~~black suit~~ ✗, dress man, ~~black dress~~ ✗, ~~woman black~~ ✗, ~~man black~~ ✗, dress, ~~black~~ ✗, suit, woman, **man** ✓ |
| Captioner: BLIP + KeyBERT | 0.12 | dress, woman, suit, ~~black~~ ✗, **man** ✓ |
| VLM only: Florence-2 (objects + detailed caption) | 0.12 | **man** ✓, woman, ~~fancy dress~~ ✗, ~~human face~~ ✗, tie, ~~image~~ ✗, young, ~~stand~~ ✗, ~~room~~ ✗, ~~white~~ ✗ |
| CLIP zero-shot (1,000-word vocabulary) | 0.00 | ~~wedding~~ ✗, formal, ~~married~~ ✗, ~~couple~~ ✗, ~~laugh~~ ✗, ~~pair~~ ✗, ~~groom~~ ✗, ~~fun~~ ✗, ~~party~~ ✗, ~~bite~~ ✗ |
| Ablation: hybrid without CLIP re-ranking | 0.12 | **man** ✓, woman, ~~black~~ ✗, dress, tie, ~~image~~ ✗, young, ~~fancy dress~~ ✗, ~~human face~~ ✗, ~~stand~~ ✗ |
| Ablation: captioner candidates + CLIP re-rank | 0.12 | dress, suit, **man** ✓, woman, ~~black~~ ✗ |
| Ablation: VLM candidates + CLIP re-rank | 0.12 | tie, **man** ✓, woman, ~~strapless~~ ✗, ~~enjoy~~ ✗, dress, ~~smile~~ ✗, ~~happy~~ ✗, ~~background~~ ✗, ~~fancy dress~~ ✗ |
| Hybrid (main): captioner ∪ VLM, CLIP re-ranked | 0.12 | **man** ✓, woman, dress, tie, ~~black~~ ✗, ~~strapless~~ ✗, ~~enjoy~~ ✗, ~~smile~~ ✗, ~~happy~~ ✗, ~~background~~ ✗ |

## 14. Image 14888 (hallucination: highest hybrid hallucination rate)

![14888](http://images.cocodataset.org/val2017/000000014888.jpg)

**Human captions:**

- A cow getting relief as it is being milked.
- A cow is being milked by a machine.
- A dairy cow suffering in confinement hooked up to a milking machine.
- A dairy cow is being milked by machine..
- Small cow sitting on a milking machine in a dirty area.

**Ground truth (>= 2 captions):** cow, dairy, machine, milk

**BLIP caption:** a black and white cow

**Florence-2 objects:** cattle

**Florence-2 detailed caption:** The image shows a black and white cow standing in a barn. The cow is drinking from a red and white bottle with a yellow label on it. The bottle appears to be made of plastic and has a cylindrical shape with a pointed end. The background is a gray wall and there is a black plastic bag on the ground next to the cow.

| Method | F1@10 | Keywords (ranked) |
|---|---|---|
| Captioner: BLIP + TF-IDF unigram (original code) | 0.14 | **cow** ✓, ~~black~~ ✗, ~~white~~ ✗ |
| Captioner: BLIP + TF-IDF uni+bigram (original code) | 0.14 | ~~white cow~~ ✗, **cow** ✓, ~~black white~~ ✗, ~~black~~ ✗, ~~white~~ ✗ |
| Captioner: BLIP + KeyBERT | 0.14 | **cow** ✓, ~~black~~ ✗, ~~white~~ ✗ |
| VLM only: Florence-2 (objects + detailed caption) | 0.14 | ~~cattle~~ ✗, ~~image~~ ✗, ~~black~~ ✗, ~~white~~ ✗, **cow** ✓, ~~stand~~ ✗, ~~barn~~ ✗, ~~drink~~ ✗, ~~red~~ ✗, ~~bottle~~ ✗ |
| CLIP zero-shot (1,000-word vocabulary) | 0.29 | **milk** ✓, **cow** ✓, ~~boot~~ ✗, ~~cattle~~ ✗, ~~grazing~~ ✗, ~~bull~~ ✗, ~~stall~~ ✗, ~~horn~~ ✗, ~~spectator~~ ✗, ~~drinking~~ ✗ |
| Ablation: hybrid without CLIP re-ranking | 0.14 | ~~black~~ ✗, ~~white~~ ✗, **cow** ✓, ~~cattle~~ ✗, ~~image~~ ✗, ~~stand~~ ✗, ~~barn~~ ✗, ~~drink~~ ✗, ~~red~~ ✗, ~~bottle~~ ✗ |
| Ablation: captioner candidates + CLIP re-rank | 0.14 | **cow** ✓, ~~black~~ ✗, ~~white~~ ✗ |
| Ablation: VLM candidates + CLIP re-rank | 0.14 | **cow** ✓, ~~cattle~~ ✗, ~~drink~~ ✗, ~~red~~ ✗, ~~barn~~ ✗, ~~cylindrical~~ ✗, ~~black~~ ✗, ~~white~~ ✗, ~~bottle~~ ✗, ~~gray~~ ✗ |
| Hybrid (main): captioner ∪ VLM, CLIP re-ranked | 0.14 | **cow** ✓, ~~black~~ ✗, ~~white~~ ✗, ~~cattle~~ ✗, ~~drink~~ ✗, ~~red~~ ✗, ~~barn~~ ✗, ~~cylindrical~~ ✗, ~~bottle~~ ✗, ~~gray~~ ✗ |

## 15. Image 78032 (hallucination: highest hybrid hallucination rate)

![78032](http://images.cocodataset.org/val2017/000000078032.jpg)

**Human captions:**

- Benches on a paved deck overlooking a waterway
- A picture of some type of park with benches and no people around.
- There are two metal benches on the patio.
- a couple of park benches on some concrete
- Two bench's sitting on the ground near a fence.

**Ground truth (>= 2 captions):** bench, park

**BLIP caption:** the bench is empty

**Florence-2 objects:** bench, building

**Florence-2 detailed caption:** The image shows a circular gazebo with a metal railing on the right side and two green benches on the left side. The bench on the bottom is empty and appears to be made of metal. In the background, there is a river with rocks and trees on both sides. The sky is blue with some clouds and there are a few buildings visible in the distance. The overall atmosphere of the image is peaceful and serene.

| Method | F1@10 | Keywords (ranked) |
|---|---|---|
| Captioner: BLIP + TF-IDF unigram (original code) | 0.17 | **bench** ✓ |
| Captioner: BLIP + TF-IDF uni+bigram (original code) | 0.17 | **bench** ✓ |
| Captioner: BLIP + KeyBERT | 0.17 | **bench** ✓ |
| VLM only: Florence-2 (objects + detailed caption) | 0.17 | **bench** ✓, ~~build~~ ✗, ~~image~~ ✗, ~~circular~~ ✗, ~~gazebo~~ ✗, metal, ~~rail~~ ✗, ~~right~~ ✗, ~~green~~ ✗, ~~leave~~ ✗ |
| CLIP zero-shot (1,000-word vocabulary) | 0.00 | patio, overlook, ~~outdoor~~ ✗, ~~pool~~ ✗, ~~setting~~ ✗, ~~enclosure~~ ✗, ~~slide~~ ✗, ~~seating~~ ✗, deck, ~~backyard~~ ✗ |
| Ablation: hybrid without CLIP re-ranking | 0.17 | **bench** ✓, ~~build~~ ✗, ~~image~~ ✗, ~~circular~~ ✗, ~~gazebo~~ ✗, metal, ~~rail~~ ✗, ~~right~~ ✗, ~~green~~ ✗, ~~leave~~ ✗ |
| Ablation: captioner candidates + CLIP re-rank | 0.17 | **bench** ✓ |
| Ablation: VLM candidates + CLIP re-rank | 0.17 | ~~build~~ ✗, **bench** ✓, ~~gazebo~~ ✗, ~~background~~ ✗, ~~circular~~ ✗, ~~visible~~ ✗, ~~atmosphere~~ ✗, ~~rail~~ ✗, ~~peaceful~~ ✗, ~~serene~~ ✗ |
| Hybrid (main): captioner ∪ VLM, CLIP re-ranked | 0.17 | **bench** ✓, ~~build~~ ✗, ~~gazebo~~ ✗, ~~background~~ ✗, ~~circular~~ ✗, ~~visible~~ ✗, ~~atmosphere~~ ✗, ~~rail~~ ✗, ~~peaceful~~ ✗, ~~serene~~ ✗ |

## 16. Image 125952 (hallucination: highest hybrid hallucination rate)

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
| Hybrid (main): captioner ∪ VLM, CLIP re-ranked | 0.14 | ~~suitcase~~ ✗, ~~bag~~ ✗, ~~tag~~ ✗, ~~duffel~~ ✗, **jacket** ✓, ~~clothe~~ ✗, ~~attach~~ ✗, ~~include~~ ✗, ~~green~~ ✗, ~~image~~ ✗ |

## 17. Image 140929 (hallucination: highest hybrid hallucination rate)

![140929](http://images.cocodataset.org/val2017/000000140929.jpg)

**Human captions:**

- The clock is on display on the side of the building outside.
- a black and white clock is hanging up outside
- A black clock with the word Kerttui showing 12:44
- a large clock hangs from a building and reads 12:43
- a big clock on a pole saying it is 12:43

**Ground truth (>= 2 captions):** black, building, clock, hang

**BLIP caption:** a clock on the side of a building

**Florence-2 objects:** clock

**Florence-2 detailed caption:** The image shows a round clock hanging from a black metal bracket. The clock has a white face with black numbers and hands. The hands of the clock are pointing to the hour hand and minute hand. The word "KERTULI" is written in black capital letters at the bottom of the face. The bracket is attached to the clock with screws. The background is blurred, but it appears to be a cloudy sky.

| Method | F1@10 | Keywords (ranked) |
|---|---|---|
| Captioner: BLIP + TF-IDF unigram (original code) | 0.14 | **clock** ✓, ~~build~~ ✗ |
| Captioner: BLIP + TF-IDF uni+bigram (original code) | 0.29 | **clock building** ✓, **clock** ✓, ~~build~~ ✗ |
| Captioner: BLIP + KeyBERT | 0.14 | **clock** ✓, ~~build~~ ✗ |
| VLM only: Florence-2 (objects + detailed caption) | 0.43 | **clock** ✓, ~~image~~ ✗, ~~round~~ ✗, **hang** ✓, **black** ✓, ~~metal~~ ✗, ~~bracket~~ ✗, white, ~~face~~ ✗, ~~number~~ ✗ |
| CLIP zero-shot (1,000-word vocabulary) | 0.14 | **clock** ✓, ~~time~~ ✗, ~~watch~~ ✗, ~~meter~~ ✗, ~~wait~~ ✗, ~~return~~ ✗, ~~logo~~ ✗, ~~kneel~~ ✗, ~~video~~ ✗, ~~background~~ ✗ |
| Ablation: hybrid without CLIP re-ranking | 0.43 | **clock** ✓, ~~image~~ ✗, ~~build~~ ✗, ~~round~~ ✗, **hang** ✓, **black** ✓, ~~metal~~ ✗, ~~bracket~~ ✗, white, ~~face~~ ✗ |
| Ablation: captioner candidates + CLIP re-rank | 0.14 | **clock** ✓, ~~build~~ ✗ |
| Ablation: VLM candidates + CLIP re-rank | 0.14 | **clock** ✓, ~~minute~~ ✗, ~~hour~~ ✗, ~~background~~ ✗, ~~number~~ ✗, ~~capital~~ ✗, ~~image~~ ✗, ~~round~~ ✗, ~~write~~ ✗, ~~appear~~ ✗ |
| Hybrid (main): captioner ∪ VLM, CLIP re-ranked | 0.14 | **clock** ✓, ~~minute~~ ✗, ~~hour~~ ✗, ~~background~~ ✗, ~~number~~ ✗, ~~capital~~ ✗, ~~image~~ ✗, ~~round~~ ✗, ~~write~~ ✗, ~~appear~~ ✗ |

## 18. Image 356125 (hallucination: highest hybrid hallucination rate)

![356125](http://images.cocodataset.org/val2017/000000356125.jpg)

**Human captions:**

- A elephant reaching out with some thing with its nose.
- Some very cute big  elephants by some people.
- there are many elephants that can be seen here in the wild
- An elephant that is putting its trunk over a fence.
- The adult elephant is stretching it's long trunk over the fence.

**Ground truth (>= 2 captions):** elephant, fence, trunk

**BLIP caption:** the elephant is gray in color

**Florence-2 objects:** elephant, log, person, sandal

**Florence-2 detailed caption:** The image shows a man standing on a wooden platform with a wooden fence in front of him. He is holding a camera and appears to be taking a photo of two elephants. The elephant on the left is standing behind the fence, while the one on the right is standing next to it. In the background, there is a grassy field with trees and hills in the distance. The sky is overcast and the overall mood of the image is peaceful and serene.

| Method | F1@10 | Keywords (ranked) |
|---|---|---|
| Captioner: BLIP + TF-IDF unigram (original code) | 0.15 | ~~color~~ ✗, **elephant** ✓, ~~gray~~ ✗ |
| Captioner: BLIP + TF-IDF uni+bigram (original code) | 0.15 | ~~color~~ ✗, **elephant** ✓, ~~gray~~ ✗ |
| Captioner: BLIP + KeyBERT | 0.15 | **elephant** ✓, ~~gray~~ ✗, ~~color~~ ✗ |
| VLM only: Florence-2 (objects + detailed caption) | 0.31 | **elephant** ✓, ~~person~~ ✗, ~~log~~ ✗, ~~sandal~~ ✗, ~~image~~ ✗, ~~man~~ ✗, ~~stand~~ ✗, ~~wooden~~ ✗, ~~platform~~ ✗, **fence** ✓ |
| CLIP zero-shot (1,000-word vocabulary) | 0.31 | **elephant** ✓, **trunk** ✓, ~~grazing~~ ✗, ~~jumbo~~ ✗, ~~zoo~~ ✗, ~~enclosure~~ ✗, ~~animal~~ ✗, ~~pair~~ ✗, ~~eating~~ ✗, ~~hang~~ ✗ |
| Ablation: hybrid without CLIP re-ranking | 0.15 | **elephant** ✓, ~~image~~ ✗, ~~gray~~ ✗, ~~man~~ ✗, ~~person~~ ✗, ~~color~~ ✗, ~~log~~ ✗, ~~stand~~ ✗, ~~sandal~~ ✗, ~~wooden~~ ✗ |
| Ablation: captioner candidates + CLIP re-rank | 0.15 | **elephant** ✓, ~~gray~~ ✗, ~~color~~ ✗ |
| Ablation: VLM candidates + CLIP re-rank | 0.15 | **elephant** ✓, ~~sandal~~ ✗, ~~serene~~ ✗, ~~peaceful~~ ✗, ~~hold~~ ✗, ~~background~~ ✗, ~~appear~~ ✗, ~~image~~ ✗, ~~right~~ ✗, ~~distance~~ ✗ |
| Hybrid (main): captioner ∪ VLM, CLIP re-ranked | 0.15 | **elephant** ✓, ~~sandal~~ ✗, ~~serene~~ ✗, ~~peaceful~~ ✗, ~~hold~~ ✗, ~~background~~ ✗, ~~appear~~ ✗, ~~image~~ ✗, ~~right~~ ✗, ~~gray~~ ✗ |

## 19. Image 364166 (hallucination: highest hybrid hallucination rate)

![364166](http://images.cocodataset.org/val2017/000000364166.jpg)

**Human captions:**

- 2 Zebras standing next to each other in plaines
- An adult and baby zebra looking onward on a field.
- Two zebras standing side by side in a field
- A young zebra with an adult zebra standing on a parched brown landscape.
- An adult and a baby zebra are on the savannah.

**Ground truth (>= 2 captions):** adult, baby, field, stand, zebra

**BLIP caption:** two zebras in a field

**Florence-2 objects:** zebra

**Florence-2 detailed caption:** The image shows two zebras standing in a dry and barren landscape. The zebra on the left is facing towards the right side of the image, with its head turned slightly to the left. It has black and white stripes on its body and a black mane and tail. Its eyes are dark and alert, and its ears are perked up. In the background, there are trees and shrubs scattered across the savanna. The sky is overcast and the ground is covered in dry grass.

| Method | F1@10 | Keywords (ranked) |
|---|---|---|
| Captioner: BLIP + TF-IDF unigram (original code) | 0.27 | **zebra** ✓, **field** ✓ |
| Captioner: BLIP + TF-IDF uni+bigram (original code) | 0.34 | **zebras field** ✓, **zebra** ✓, **field** ✓ |
| Captioner: BLIP + KeyBERT | 0.27 | **zebra** ✓, **field** ✓ |
| VLM only: Florence-2 (objects + detailed caption) | 0.27 | **zebra** ✓, ~~image~~ ✗, **stand** ✓, ~~dry~~ ✗, ~~barren~~ ✗, landscape, ~~leave~~ ✗, ~~face~~ ✗, ~~right~~ ✗, ~~head~~ ✗ |
| CLIP zero-shot (1,000-word vocabulary) | 0.27 | **zebra** ✓, ~~striped~~ ✗, ~~grazing~~ ✗, ~~animal~~ ✗, ~~tusk~~ ✗, ~~pair~~ ✗, ~~crossing~~ ✗, ~~pasture~~ ✗, **adult** ✓, ~~size~~ ✗ |
| Ablation: hybrid without CLIP re-ranking | 0.40 | **zebra** ✓, ~~image~~ ✗, **field** ✓, **stand** ✓, ~~dry~~ ✗, ~~barren~~ ✗, landscape, ~~leave~~ ✗, ~~face~~ ✗, ~~right~~ ✗ |
| Ablation: captioner candidates + CLIP re-rank | 0.27 | **zebra** ✓, **field** ✓ |
| Ablation: VLM candidates + CLIP re-rank | 0.13 | **zebra** ✓, ~~savanna~~ ✗, ~~stripe~~ ✗, ~~mane~~ ✗, ~~tail~~ ✗, ~~alert~~ ✗, ~~barren~~ ✗, ~~head~~ ✗, ~~black~~ ✗, ~~ear~~ ✗ |
| Hybrid (main): captioner ∪ VLM, CLIP re-ranked | 0.13 | **zebra** ✓, ~~savanna~~ ✗, ~~stripe~~ ✗, ~~mane~~ ✗, ~~tail~~ ✗, ~~alert~~ ✗, ~~barren~~ ✗, ~~head~~ ✗, ~~black~~ ✗, ~~ear~~ ✗ |

## 20. Image 456292 (hallucination: highest hybrid hallucination rate)

![456292](http://images.cocodataset.org/val2017/000000456292.jpg)

**Human captions:**

- A cat climbing into a cat door on a wall.
- A picture of a cat on a wall.
- A picture of a cat going through a cat door has been put on the wall.
- A dirty floor and wall with a black kit going into a trap door.
- Cat going inside house through small opening on door.

**Ground truth (>= 2 captions):** cat, door, picture, wall

**BLIP caption:** a toilet with graffiti on the side of it

**Florence-2 objects:** bottle, scissors, toilet

**Florence-2 detailed caption:** The image shows a white wall with a black and white graffiti on it. The wall appears to be old and weathered, with peeling paint and cracks. On the left side of the wall, there is a wooden frame with a green plant growing on top. Next to the frame, there are two small pieces of graffiti, one of which is a square with a pair of scissors in the center. The scissors are black and appear to be made of metal. The word "SPARK" is written in black graffiti below the scissors. The floor is made of brick tiles, and there are a few discarded items scattered around the

| Method | F1@10 | Keywords (ranked) |
|---|---|---|
| Captioner: BLIP + TF-IDF unigram (original code) | 0.00 | ~~graffiti~~ ✗, ~~toilet~~ ✗ |
| Captioner: BLIP + TF-IDF uni+bigram (original code) | 0.00 | ~~graffiti~~ ✗, ~~toilet~~ ✗ |
| Captioner: BLIP + KeyBERT | 0.00 | ~~toilet~~ ✗, ~~graffiti~~ ✗ |
| VLM only: Florence-2 (objects + detailed caption) | 0.14 | ~~toilet~~ ✗, ~~scissor~~ ✗, ~~bottle~~ ✗, ~~image~~ ✗, ~~white~~ ✗, **wall** ✓, black, ~~graffiti~~ ✗, ~~appear~~ ✗, ~~old~~ ✗ |
| CLIP zero-shot (1,000-word vocabulary) | 0.00 | ~~fridge~~ ✗, ~~refrigerator~~ ✗, ~~stove~~ ✗, ~~spray~~ ✗, ~~toilet~~ ✗, ~~paint~~ ✗, ~~mug~~ ✗, ~~spot~~ ✗, ~~tag~~ ✗, ~~stool~~ ✗ |
| Ablation: hybrid without CLIP re-ranking | 0.14 | ~~toilet~~ ✗, ~~graffiti~~ ✗, ~~scissor~~ ✗, ~~image~~ ✗, ~~white~~ ✗, ~~bottle~~ ✗, **wall** ✓, black, ~~appear~~ ✗, ~~old~~ ✗ |
| Ablation: captioner candidates + CLIP re-rank | 0.00 | ~~graffiti~~ ✗, ~~toilet~~ ✗ |
| Ablation: VLM candidates + CLIP re-rank | 0.14 | ~~graffiti~~ ✗, ~~scissor~~ ✗, ~~toilet~~ ✗, ~~paint~~ ✗, **wall** ✓, ~~pair~~ ✗, ~~frame~~ ✗, ~~appear~~ ✗, ~~discard~~ ✗, ~~image~~ ✗ |
| Hybrid (main): captioner ∪ VLM, CLIP re-ranked | 0.14 | ~~graffiti~~ ✗, ~~toilet~~ ✗, ~~scissor~~ ✗, ~~paint~~ ✗, **wall** ✓, ~~pair~~ ✗, ~~frame~~ ✗, ~~appear~~ ✗, ~~discard~~ ✗, ~~image~~ ✗ |
