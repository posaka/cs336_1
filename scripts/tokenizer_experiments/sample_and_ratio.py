import time

from cs336_basics.bpe_tokenizer import Tokenizer

tokenizer_ts = Tokenizer.from_files(
    vocab_filepath="output/TinyStoriesV2-GPT4-train.txt_vocab.json",
    merges_filepath="output/TinyStoriesV2-GPT4-train.txt_merges.json",
    special_tokens=["<|endoftext|>"]
)

tokenizer_owt = Tokenizer.from_files(
    vocab_filepath="output/owt_train.txt_vocab.json",
    merges_filepath="output/owt_train.txt_merges.json",
    special_tokens=["<|endoftext|>"]
)

text_ts = """
u don't have to be scared of the loud dog, I'll protect you". The mole felt so safe with the little girl. She was very kind and the mole soon came to trust her. He leaned against her and she kept him safe. The mole had found his best friend.
<|endoftext|>
Once upon a time, in a warm and sunny place, there was a big pit. A little boy named Tom liked to play near the pit. One day, Tom lost his red ball. He was very sad.
Tom asked his friend, Sam, to help him search for the ball. They looked high and low, but they could not find the ball. Tom said, "I think my ball fell into the pit."
Sam and Tom went close to the pit. They were scared, but they wanted to find the red ball. They looked into the pit, but it was too dark to see. Tom said, "We must go in and search for my ball."
They went into the pit to search. It was dark and scary. They could not find the ball. They tried to get out, but the pit was too deep. Tom and Sam were stuck in the pit. They called for help, but no one could hear them. They were sad and scared, and they never got out of the pit.
<|endoftext|>


Tom and Lily were playing with their toys in the living room. They liked to build towers and bridges with their blocks and cars. Tom was very proud of his tall tower. He wanted to make it even taller, so he reached for more blocks.
"Tom, can I have some blocks too?" Lily asked. She wanted to make a bridge for her cars.
"No, these are mine. Go find your own," Tom said. He did not want to share with his sister. He pulled the blocks closer to him.
Lily felt sad and angry. She did not think Tom was being nice. She looked at his tower and had an idea. She decided to pull one of the blocks at the bottom of the tower.
Suddenly, the tower fell down with a loud crash. All the blocks and cars scattered on the floor. Tom and Lily were shocked. They felt the floor shake and heard a rumble. It was an earthquake!
"Mommy! Daddy!" they cried. They were scared and ran to their parents, who were in the kitchen.
"Are you okay, kids?" Mommy asked. She hugged them and checked if they were hurt.
"We're okay, Mommy. But our toys are broken," Lily said.
"I'm sorry, Lily. But toys are not important. You are important. We are safe and together. That's what matters," Mommy said.
Tom felt sorry for what he did. He realized he was selfish and mean to his sister. He saw how scared she was during the earthquake. He wanted to make her happy.
"Lily, I'm sorry I did not share with you. You can have all the blocks you want. I love you, sister," Tom said.
Lily smiled and hugged him. She forgave him and thanked him. She loved him too.
They went back to the living room and cleaned up their toys. They decided to build something together. They made a big house with a garden and a fence. They put their cars and dolls inside. They were happy and proud of their work.
Mommy and Daddy came to see their house. They praised them and gave them a treat. It was a lemon cake. It was sour, but they liked it. They learned that sharing is caring, and that family is sweet.
<|endoftext|>

Once upon a time there was a little girl named Lucy. She loved to go to the store to buy sweets with her mom and dad. On this special day, Lucy entered the store with her mom and dad, feeling so excited.
As they were looking around, Lucy noticed a little girl playing with a toy in the corner of the store. She gasped in excitement and ran towards her. Lucy asked if she could play too but the little girl said no. She was rather grumpy and was not in the mood to play.
Lucy's mom saw what was going on and told Lucy, "Let's try to be peaceful and kind to her. Have patience and understanding. Together, you can both be happy!"
So, Lucy smiled at the girl and said, "Can we play together?" The little girl softened and smiled back. She agreed to share the toy and even let Lucy have a turn first.
Lucy and the little girl played together happily. In the end, they both learnt an important lesson: be peaceful, kind, and understanding when faced with a conflict. And that is why Lucy and the little girl became great friends.
<|endoftext|>
One morning, a cat named Tom woke up. He felt happy because the sun was shining. Tom wanted to start his day, so he did a big stretch. He stretched his legs, his back, and his tail. It felt easy and good.
Tom went outside to play. He saw his friend, a dog named Max. Max was also stretching in the morning sun. They both felt very happy. They decided to play together and have fun all day.
At the end of the day, Tom and Max were tired. They had played all day and had lots of fun. They said goodbye to each other and went to their homes. Before going to sleep, they both did another easy stretch. Tom knew that tomorrow would be another happy morning.
<|endoftext|>


Lily and Tom were twins who liked to decorate things. They had a big box of crayons, stickers, and glitter. One day, they found a shiny copper pot in the kitchen. It was Mom's pot, but she was not home. Lily and Tom wanted to make it more pretty.
They took the pot to their room and put it on the floor. They opened their box of crayons, stickers, and glitter. They started to draw and stick and sprinkle on the pot. They made colorful shapes and patterns. They thought the pot looked very nice.
But they were clumsy. They did not see that they also made a big mess. They spilled glitter on the floor and the bed. They stuck stickers on the wall and the door. They drew crayons on the window and the dresser. They did not hear Mom come home.
Mom saw the mess in the kitchen. She saw the glitter, the stickers, and the crayons. She was angry. She followed the trail to their room. She saw the pot. She saw the floor, the bed, the wall, the door, the window, and the dresser. She was very angry.
She said, "Lily and Tom, what did you do? You ruined my pot and my room. You are very naughty. You have to clean up everything. And you have to say sorry."
Lily and Tom were scared. They did not mean to make Mom angry. They only wanted to decorate the pot. They said, "Sorry, Mom. We love you. We will clean up. Please don't be mad."
Mom sighed. She was still angry, but she also loved them. She said, "I love you too, but you have to be careful. You can't touch my things without asking. And you can't make a mess like this. You have to learn to be more tidy and respectful."
Lily and Tom nodded. They hugged Mom and said, "We will, Mom. We will." They took a broom, a dustpan, and a cloth. They started to clean up their mess. They hoped Mom would forgive them. They learned their lesson. They would not decorate Mom's pot again.
<|endoftext|>

Once upon a time, there was a king. He was a big and strong king who ruled over his kingdom. One day, he wanted to take a nice and long bath, so he filled up his big bathtub with warm water. He wanted to feel relaxed and so he soaked in the tub for a really long time.
When he had finished soaking and stepped out of the bathtub, the king noticed that the water had spilled out of the tub and all over the floor. He felt guilty that he had made such a mess, so he quickly grabbed a cloth and began to clean it up.
The king got so hot from cleaning up the mess that he decided to take another soak in the bathtub. He put a lot of bubbles in the water to make it nice and bubbly. He relaxed again and felt all the worries wash away.
The king was so happy that he had been able to clean up the mess he had made and enjoy a nice soak. He dried off and wrapped himself up in a big towel. Then, the king went back to ruling his kingdom and enjoying his lovely baths.
<|endoftext|>


Lily and Max were playing in the park with their mom. They liked to slide, swing, and run on the grass. They also liked to listen to the birds that made whistles in the trees.
"Look, mom, a red bird!" Lily said, pointing to a cardinal.
"That's a pretty bird, Lily. Do you know what it is called?" mom asked.
"A cardinal, mom. I learned it in school," Lily said proudly.
"Very good, Lily. And do you know what that yellow bird is, Max?" mom asked, pointing to a canary.
"A canary, mom. I learned it in school, too," Max said.
"Wow, you are both very smart. Do you want to learn another bird name?" mom asked.
"Yes, mom, yes!" Lily and Max said.
"OK, see that blue bird over there? That's a blue jay. It has a very loud whistle. Can you try to whistle like it?" mom asked.
Lily and Max tried to whistle, but they only made funny noises. They laughed and mom laughed, too.
"Whistling is hard, mom. How do you do it?" Lily asked.
"It takes practice, Lily. Maybe when you are older, you can whistle better. But you know what? You don't need to whistle to have fun. You can sing, or clap, or dance, or make any sound you like," mom said.
"I like to sing, mom. Can we sing a song?" Max asked.
"Sure, Max. What song do you want to sing?" mom asked.
"How about 'Twinkle, Twinkle, Little Star'?" Max suggested.
"OK, let's sing it together," mom said.
They sang the song and looked at the sky. The sun was shining and the clouds were light and fluffy.
"That was a nice song, mom. But I'm feeling sleepy now. Can we nap?" Lily asked.
"Me too, mom. Can we nap?" Max asked.
"Of course, my sweeties. Let's go to the car and nap. You had a busy day," mom said.
They walked to the car and mom buckled them in their seats. She gave them each a kiss and a hug.
"Sleep well, my loves. I'll wake you up when we get home," mom said.
Lily and Max closed their eyes and fell asleep. They dreamed of birds and stars and whistles. They were happy.
<|endoftext|>
Once upon a time, there was a big bow. The bow was very strong and reliable. It was the best bow in the town. Everyone liked the bow and wanted to use it. They knew it would help them do their work.
One day, a man wanted to test the bow. He was not a good man. He wanted to see if the bow was really strong. He pulled and pulled on the bow. He wanted to see if it would break.
The bow did not break because it was strong. But the man did not stop. He pulled harder and harder. At last, the bow broke. The man was not happy. The town was sad. They lost their best bow.
<|endoftext|>
Once upon a time, there was a little girl named Lily. She lived in a small, tidy house with her mom, dad, and her dog, Max. Lily loved to play with Max in the backyard. They would run, jump, and have lots of fun together.
One day, Lily's mom said, "Lily, I have a special treat for you and Max!" She gave Lily a big, yummy cookie and Max a tasty bone. Lily was very happy and said, "Thank you, mom!" But then, she had an idea. She wanted to save the cookie and the bone for later.
Lily put the cookie and the bone in a secret place under her bed. She forgot about them for a few days. When she remembered the treats, she found that the cookie was all broken and the bone was dirty. The treats were spoiled. Lily was sad, but she learned that it's better to enjoy treats when they are fresh and clean.
<|endoftext|>
Once upon a time, in a small house, there lived a little boy named Tim. Tim was an intelligent boy who loved to learn new things. One day, he found a big book about ghosts. He read the book and learned that ghosts could be nice or scary.
One day, Tim met a friendly ghost named Gigi. Gigi was lost and needed help. Tim wanted to show Gigi that he was a good friend. So, he picked up Gigi's favorite toy, a round ball. But, as he was playing with the ball, he accidentally let it drop. The ball broke into pieces. Tim felt sad and said sorry to Gigi.
Gigi smiled and told Tim that it was okay. She said that everyone makes mistakes. The important thing is to say sorry and learn from them. Tim learned that being a good friend means helping each other and being kind. And from that day on, Tim and Gigi became the best of friends.
<|endoftext|>
"""


text_owt = """
LOUISVILLE, Ky. — A few unflattering reviews are to be expected with any hotel, particularly one whose rates start at $49 per night. But while complaints about shabby rooms and thin towels are common in the industry, ones like these, from TripAdvisor.com, are not: “It is a clean hotel but there are a lot of homeless people there.” “Run far far away!!!!! This is a homeless shelter, not a hotel!” “DO NOT STAY HERE UNLESS YOU ARE HOMELESS… All of the workers are former addicts/homeless people.” Hotel Louisville, 12 stories of brick adorned with a large white cross, is indeed a hotel and event space open to the public. At the same time, it is a transitional-housing facility, substance-abuse recovery center and job-training site owned and operated by Wayside Christian Mission, a nonprofit that shelters and feeds the city’s homeless population. Wayside bought the building at a foreclosure auction in 2009, never intending to rent rooms to the general public. It was simply a place to house the homeless. But as expenses mounted and travelers came through the lobby, remembering what used to be a Holiday Inn and seeking a place to stay, Wayside began to make use of its empty rooms. Four years later, Hotel Louisville is in many ways an improbable success, serving addicts and the homeless while turning a profit from hotel guests and banquets, even during the recession. Perhaps the nation’s only such hybrid, it defies the usual categories — homeless shelter and charity; hotel and for-profit enterprise — and reflects a growing embrace of commerce by social-services groups normally funded by government and foundation grants. Yet Wayside’s pivot from a traditional model of charity toward the seductions of business tells its own complicated tale, showing just how hard it is to do good.

Not In My Backyard

The lobby of Hotel Louisville Pat McDonogh for Al Jazeera America Every homeless shelter has a NIMBY problem. Try building a new facility or renovating an old one and the neighbors come out of the woodwork to protest each additional bed. But the battle waged against Hotel Louisville was unusual even in the long history of Wayside Christian Mission, founded in 1957. The saga began six years ago, after the group finally raised enough money to replace its worn-out transitional-housing facility for women and kids. Initially, the married couple at Wayside’s helm — Tim Moseley, a bearded, heavyset minister, and his wife, Nina, an attorney with waist-length platinum blonde hair — intended to build on property it already owned along gentrifying Market Street. Real-estate developers with city-hall ties killed the plan, claiming the need for “historic preservation,” and forced Wayside to sell its Market Street building. The Moseleys then tried to buy a former school, but that effort was blocked by irate neighbors and a zoning decision effectively prohibiting new homeless shelters in the city. The ban was later declared unlawful by the federal Department of Housing and Urban Development.

Then, in early 2009, the Moseleys heard that the downtown Holiday Inn, nicknamed “Hotel Louisville,” would be sold at a foreclosure auction. The final price tag of $10 million depleted all the funds Wayside had raised through its years-long capital campaign and proceeds from the Market Street sale, but at 187 rooms and 169,400 square feet, the building could house hundreds. Eighty-three homeless women moved into the hotel in November. Shortly thereafter, with utility costs mounting and many floors vacant, the Moseleys saw an opportunity. “People kept coming through and asking for a room,” Nina Moseley recalled. So Wayside opened Hotel Louisville to the public while continuing to provide shelter and substance-abuse recovery services to women in need, free of charge.

Home at a hotel

The hotel’s high-ceilinged lobby resembles that of a ski resort, with an elaborate chandelier, a grand piano and extensive wood paneling. It’s a busy crossroads of guests and long-term residents — plus thrifty diners lured by the $5 soul food-buffet in the adjacent restaurant. I first visited Hotel Louisville in June and recently returned for a five-day stay. After checking in at the front desk, I took a well-worn elevator to my room on the ninth floor, one of five levels open to the general public. It was a standard, budget-rate hotel room: clean and air-conditioned, with a TV and small desk free of flourish.

Cassie Lintz settles down for the night with her daughters Kendal, age 4, and Chloe, age 6, on right. Pat McDonogh for Al Jazeera America I’d soon learn that the residents’ quarters, on floors four, five, six and eleven, are homey and personalized, more like tiny apartments than hotel rooms sanitized with Smells BeGone. To date, between 96 and 162 people at a time — mostly women in recovery, but also some children and a few men — have lived in the hotel. Cassie Lintz and her daughters, preschooler Kendal and first-grader Chloe, know the place better than most. Several months ago, they moved in for a second time. “I had almost two years clean when I relapsed. So I came back here to do this again and get back on track,” Lintz said of her struggle with prescription painkillers.

She and the two round-faced, sandy-haired girls were sharing a room on the hotel’s family floor, home to several mostly single-parent units. Generally, substance-abuse centers require parents to come alone, leaving their children behind. Hotel Louisville is a rarity even among family-based recovery programs, giving clients with children a free, private room, with child care and activities included. Upstairs, on one of the singles floors, Yolanda Thomas wore her reading glasses to study the Bible in bed. She’d arrived at Hotel Louisville in July, having slept off her last high on a bus from Virginia. She was living in a tidy double with another “girl in the program,” splitting a bathroom, nightstand, TV and table. Thomas’s shoes — including several pairs of pointy high heels she has little occasion to wear — were lined up along the wall.

Recovering through work?

At early-morning meditation on a recent Friday, Thomas and about two dozen other women — in varying degrees of wakefulness, young and old, white and African-American — sat in a circle of chairs in the first-floor chapel. Everyone clutched a Bible and The Big Book from Alcoholics Anonymous. A few brought young children, who played in the back or snoozed in their strollers. (The day care wasn’t yet open.) Hotel manager Virginia Taylor, or “Miss V,” entered the room around 8 a.m. Short and stocky with freckled brown skin and oiled hair, she’s a former addict with 22 years clean and nearly as much peer-counseling experience. Taylor oversees Wayside’s recovery program and leads the gospel choir. In a thick Southern accent full of tapering R’s, she speaks with the air of a preacher or prison warden. “The disease does not promise you it’ll be easy. But you have a daily choice to stay sober. Choose to live,” she said. Taylor led the community meeting, a chance for residents to express grievances with the facility and with one another. Women clapped for every submission of “consequences” — 10,000-word reflections written on handfuls of notebook paper — the punishment for minor infractions, like missing a work shift or neglecting to sign out. The meeting concluded with a collective Lord’s Prayer, and the women then split up for work. Work therapy — performing housekeeping, food service, security and laundry for public hotel guests — is a key component of Wayside’s recovery program.

"""

# ids_ts = tokenizer_ts.encode(text_ts)
# ratio_ts = len(text_ts.encode("utf-8")) / len(ids_ts)
# print(f"ratio: {ratio_ts}")
start = time.time()
ids_owt = tokenizer_owt.encode(text_owt)
end = time.time()
time_to_tokenize = end - start

text_len = len(text_owt.encode("utf-8"))
throughput = text_len / time_to_tokenize
print(f"throughput: {throughput}")
print(f"tokenizing the Pile dataset(825GB of text) will cost {825 * 1000 * 1000 * 1000 / throughput}s")

ratio_owt = len(text_owt.encode("utf-8")) / len(ids_owt)
print(f"ratio: {ratio_owt}")

# with open("output/TinyStories_sample_ids.txt", "w", encoding="utf-8") as f:
#     f.write(str(ids))
