"""
Generates synthetic multi-turn airline customer-service chat transcripts
(the "call transcripts, chat logs" data type this role's JD names directly).

Each conversation has a ground-truth intent, a scripted emotional trajectory
(frustration that may escalate or de-escalate depending on how the agent
turn resolves it), and an escalation outcome. Text is template-based with
randomized phrasing/word choice so there's real lexical variety for a text
classifier to learn from, not just labels with no signal.
"""
import random
import pandas as pd
import numpy as np

random.seed(42)
np.random.seed(42)

GREETINGS = ["Hi, ", "Hello, ", "Hi there, ", "Hey, quick question - ", "", "", ""]
CLOSERS = [" Thanks.", " Please let me know.", " Appreciate your help.", "", "", ""]

INTENTS = {
    "flight_change": {
        "openers": [
            "I need to change my flight from {city1} to {city2} next week.",
            "Can I move my {city1} to {city2} flight to a different date?",
            "I'd like to reschedule my upcoming flight, is that possible?",
            "How much does it cost to change my flight departing {date}?",
            "I need to switch my travel dates for an upcoming trip.",
            "Is it possible to move my flight to next week instead?",
            "I need to adjust my reservation, my plans changed.",
            "Can you help me pick a different flight time for my trip?",
        ],
        "escalation_base": 0.12,
    },
    "cancellation_refund": {
        "openers": [
            "My flight was cancelled and I still haven't gotten my refund.",
            "I want to cancel my booking and get a refund, it's been {days} days.",
            "Where is my refund for the flight I cancelled last month?",
            "This is the third time I'm asking about my refund status.",
            "I need to cancel my upcoming trip, what's your refund policy?",
            "My money hasn't come back after I cancelled weeks ago.",
            "Can you check on my refund request from {days} days ago?",
            "I cancelled my reservation and want to know when I'll be reimbursed.",
        ],
        "escalation_base": 0.42,
    },
    "flight_status": {
        "openers": [
            "Is flight {flightnum} still on time today?",
            "Can you check the status of my connecting flight?",
            "What gate is flight {flightnum} departing from?",
            "I heard there might be a delay, can you confirm?",
            "Can you tell me if my flight today is on schedule?",
            "What time is my flight actually leaving?",
            "I want to confirm my connection will still work today.",
            "Any updates on flight {flightnum}'s departure time?",
        ],
        "escalation_base": 0.08,
    },
    "baggage_issue": {
        "openers": [
            "My checked bag never showed up at baggage claim.",
            "I was charged twice for my checked bag, can you fix this?",
            "My suitcase arrived damaged, what do I do?",
            "I need to know the baggage allowance for my ticket.",
            "My luggage is missing after landing today.",
            "Can you tell me how many bags I'm allowed to check?",
            "I think there was a billing error on my bag fee.",
            "My bag arrived broken, who do I report this to?",
        ],
        "escalation_base": 0.25,
    },
    "loyalty_program": {
        "openers": [
            "My SkyMiles points from last trip never posted to my account.",
            "How many miles do I need for a free upgrade?",
            "Can you check my elite status progress this year?",
            "I didn't get credit for a flight I took last month.",
            "My rewards account is missing miles from a recent trip.",
            "What's the fastest way to reach elite status this year?",
            "Can you look into my loyalty account, something looks off?",
            "I'd like to check my mileage balance and status level.",
        ],
        "escalation_base": 0.15,
    },
    "booking_new": {
        "openers": [
            "I'd like to book a flight from {city1} to {city2} for {date}.",
            "What are my options for a one-way trip to {city2} next month?",
            "Can you help me find the cheapest flight to {city2}?",
            "I need to book 3 seats together for a family trip.",
            "I'm planning a trip to {city2}, what flights are available?",
            "Can you help me set up a new reservation for next month?",
            "I want to book a round trip to {city2}, what do you have?",
            "Looking to travel to {city2} soon, what are my options?",
        ],
        "escalation_base": 0.05,
    },
    "complaint_delay": {
        "openers": [
            "My flight was delayed 6 hours and I missed my connection, this is unacceptable.",
            "I've been sitting on the tarmac for 2 hours with no explanation.",
            "This is the second delayed flight this month, I want compensation.",
            "Nobody told us about the delay until we were already at the gate.",
            "My flight keeps getting pushed back and nobody will tell me why.",
            "I missed an important event because of how late my flight was.",
            "This delay has completely ruined my travel plans.",
            "I want to file a complaint about how today's delay was handled.",
        ],
        "escalation_base": 0.55,
    },
    "general_inquiry": {
        "openers": [
            "What's your policy on traveling with a pet?",
            "Do you offer discounts for military families?",
            "Can I bring a carry-on and a personal item?",
            "What's the check-in process for international flights?",
            "Do you allow unaccompanied minors on flights?",
            "What identification do I need for domestic travel?",
            "Can you explain your policy on traveling while pregnant?",
            "What amenities are available on longer flights?",
        ],
        "escalation_base": 0.04,
    },
}

CITIES = ["Atlanta", "New York", "Los Angeles", "Chicago", "Miami", "Seattle", "Denver", "Boston"]

AGENT_GOOD = [
    "I completely understand the frustration, let me look into that right away.",
    "I'm sorry for the trouble. I've found your record and I can help with this now.",
    "Thank you for your patience, I can take care of that for you today.",
    "I see the issue. Let me get this resolved for you immediately.",
]
AGENT_NEUTRAL = [
    "Let me pull up your reservation.",
    "One moment while I check that for you.",
    "I can look into this, give me a moment.",
    "Let me see what options are available.",
]
AGENT_BAD = [
    "I'm not able to process that from this system, you'll need to call back.",
    "That department handles refunds separately, I can't help with that here.",
    "I don't see anything I can do on my end for this.",
    "You'll need to speak with a supervisor about that request.",
]

CUSTOMER_FOLLOWUP_NEG = [
    "This is really frustrating, I've been dealing with this for days.",
    "I don't understand why this is so difficult to resolve.",
    "This is unacceptable, I want to speak to someone else.",
    "I'm extremely disappointed with how this is being handled.",
]
CUSTOMER_FOLLOWUP_POS = [
    "Okay, thank you for looking into that.",
    "I appreciate you helping me sort this out.",
    "That sounds good, thank you.",
    "Great, thanks for taking care of this.",
]
CUSTOMER_FOLLOWUP_NEUTRAL = [
    "Okay, how long will that take?",
    "Alright, what do you need from me?",
    "Understood, please go ahead.",
    "Okay, let me know what you find.",
]

AMBIGUOUS_PAIRS = [
    ("cancellation_refund", "complaint_delay", "My flight got cancelled because of the delay and I still don't have my money back."),
    ("flight_change", "booking_new", "I need to change my trip to {city2}, or maybe just book a new one, not sure which is better."),
    ("baggage_issue", "complaint_delay", "Because of the delay I missed my bag transfer and now it's lost."),
    ("loyalty_program", "booking_new", "I want to book a flight to {city2} using my miles, can you check my balance first?"),
]

conversations = []
turns = []
conv_id = 0

for intent, cfg in INTENTS.items():
    n_conversations = random.randint(70, 90)
    for _ in range(n_conversations):
        conv_id += 1
        city1, city2 = random.sample(CITIES, 2)
        opener = random.choice(cfg["openers"]).format(
            city1=city1, city2=city2,
            date=f"{random.randint(1,28)}/{random.randint(7,12)}",
            days=random.randint(5, 30),
            flightnum=f"DL{random.randint(100,2999)}",
        )
        opener = random.choice(GREETINGS) + opener + random.choice(CLOSERS)

        # escalation probability depends on intent base rate, nudged by whether
        # the agent's response (randomly good/neutral/bad) resolves the issue
        agent_quality = random.choices(["good", "neutral", "bad"], weights=[0.45, 0.35, 0.20])[0]
        base_esc = cfg["escalation_base"]
        if agent_quality == "bad":
            esc_prob = min(0.95, base_esc + 0.35)
        elif agent_quality == "good":
            esc_prob = max(0.02, base_esc - 0.15)
        else:
            esc_prob = base_esc
        escalated = random.random() < esc_prob

        n_turns = random.randint(3, 5)
        conv_turns = []
        # turn 1: customer opener
        conv_turns.append(("customer", opener))
        # turn 2: agent response
        agent_line = {"good": AGENT_GOOD, "neutral": AGENT_NEUTRAL, "bad": AGENT_BAD}[agent_quality]
        conv_turns.append(("agent", random.choice(agent_line)))
        # turn 3: customer follow-up, tone depends on trajectory
        if escalated:
            followup_pool = CUSTOMER_FOLLOWUP_NEG
        elif agent_quality == "good":
            followup_pool = CUSTOMER_FOLLOWUP_POS
        else:
            followup_pool = CUSTOMER_FOLLOWUP_NEUTRAL
        conv_turns.append(("customer", random.choice(followup_pool)))

        for extra in range(n_turns - 3):
            if escalated:
                conv_turns.append(("agent", random.choice(AGENT_NEUTRAL + AGENT_BAD)))
                conv_turns.append(("customer", random.choice(CUSTOMER_FOLLOWUP_NEG)))
            else:
                conv_turns.append(("agent", random.choice(AGENT_GOOD + AGENT_NEUTRAL)))
                conv_turns.append(("customer", random.choice(CUSTOMER_FOLLOWUP_POS + CUSTOMER_FOLLOWUP_NEUTRAL)))

        for i, (speaker, text) in enumerate(conv_turns):
            turns.append({
                "conv_id": conv_id, "turn_number": i + 1, "speaker": speaker, "text": text,
            })

        conversations.append({
            "conv_id": conv_id,
            "intent": intent,
            "agent_quality": agent_quality,
            "n_turns": len(conv_turns),
            "escalated": escalated,
            "full_text": " ".join(t for _, t in conv_turns),
            "opener_text": opener,
        })

conv_df = pd.DataFrame(conversations)
turns_df = pd.DataFrame(turns)

# --- inject ambiguous cross-intent conversations (harder, realistic cases) ---
for _ in range(40):
    true_intent, confusable_intent, template = random.choice(AMBIGUOUS_PAIRS)
    conv_id += 1
    city1, city2 = random.sample(CITIES, 2)
    opener = template.format(city2=city2)
    opener = random.choice(GREETINGS) + opener + random.choice(CLOSERS)

    agent_quality = random.choices(["good", "neutral", "bad"], weights=[0.4, 0.35, 0.25])[0]
    escalated = random.random() < (0.3 if agent_quality != "good" else 0.1)

    conv_turns = [("customer", opener)]
    agent_line = {"good": AGENT_GOOD, "neutral": AGENT_NEUTRAL, "bad": AGENT_BAD}[agent_quality]
    conv_turns.append(("agent", random.choice(agent_line)))
    followup_pool = CUSTOMER_FOLLOWUP_NEG if escalated else CUSTOMER_FOLLOWUP_NEUTRAL
    conv_turns.append(("customer", random.choice(followup_pool)))

    for i, (speaker, text) in enumerate(conv_turns):
        turns.append({"conv_id": conv_id, "turn_number": i + 1, "speaker": speaker, "text": text})

    conversations.append({
        "conv_id": conv_id, "intent": true_intent, "agent_quality": agent_quality,
        "n_turns": len(conv_turns), "escalated": escalated,
        "full_text": " ".join(t for _, t in conv_turns), "opener_text": opener,
    })

conv_df = pd.DataFrame(conversations)
turns_df = pd.DataFrame(turns)


conv_df.to_csv("/home/claude/nlp_customer_care/data/conversations.csv", index=False)
turns_df.to_csv("/home/claude/nlp_customer_care/data/turns.csv", index=False)

print(f"Generated {len(conv_df)} conversations, {len(turns_df)} turns")
print(conv_df["intent"].value_counts())
print(f"Overall escalation rate: {conv_df['escalated'].mean():.1%}")
