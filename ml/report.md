# DevoMe model report

Base model: `sentence-transformers/all-MiniLM-L6-v2`. Trained on 81,396 examples for 2 epochs in 25.2 minutes on cuda.

## Held-out topics

671 OpenBible topics the model never saw in training, each searched against all 14,345 passages.

| Metric | Original | Fine-tuned |
|---|---|---|
| Hit@1 (best match was one readers voted for) | 0.180 | 0.247 |
| Hit@10 (a voted passage in the top 10) | 0.498 | 0.648 |
| Recall@10 (share of voted passages in the top 10) | 0.106 | 0.158 |
| MRR@10 (how high the first good match ranks) | 0.279 | 0.365 |

## Everyday feelings (Psalms only)

Top 5 passages from each model. Judge these yourself: they're the best guide to how it will feel in the app.

### “Honestly I'm exhausted. Work has been nonstop and I can't switch my brain off at night.”

| Original | Fine-tuned |
|---|---|
| Ps.77.12 (0.45) | Ps.77.12 (0.56) |
| Ps.3.5 (0.33) | Ps.119.148 (0.53) |
| Ps.119.148 (0.32) | Ps.1.2 (0.52) |
| Ps.4.8 (0.31) | Ps.3.5 (0.51) |
| Ps.6.6 (0.31) | Ps.4.8 (0.50) |

> Fine-tuned top pick, Ps.77.12: I will also meditate on all your work, and consider your doings.

### “My dad passed away last month and some days I can't stop crying.”

| Original | Fine-tuned |
|---|---|
| Ps.39.12 (0.45) | Ps.34.17-Ps.34.18 (0.65) |
| Ps.88.13 (0.45) | Ps.6.1-Ps.6.10 (0.63) |
| Ps.42.3 (0.45) | Ps.120.1 (0.62) |
| Ps.142.1 (0.42) | Ps.34.17-Ps.34.19 (0.62) |
| Ps.30.2 (0.41) | Ps.34.18 (0.61) |

> Fine-tuned top pick, Ps.34.17-Ps.34.18: The righteous cry, and Yahweh hears, and delivers them out of all their troubles. Yahweh is near to those who have a broken heart, and saves those who have a crushed spirit.

### “I got the job!! I'm so thankful, I can't believe it.”

| Original | Fine-tuned |
|---|---|
| Ps.118.24 (0.40) | Ps.126.3 (0.63) |
| Ps.139.14 (0.40) | Ps.56.11 (0.55) |
| Ps.32.11 (0.36) | Ps.118.24 (0.54) |
| Ps.126.3 (0.36) | Ps.118.6 (0.54) |
| Ps.9.2 (0.36) | Ps.56.3 (0.54) |

> Fine-tuned top pick, Ps.126.3: Yahweh has done great things for us, and we are glad.

### “I feel like nobody would notice if I disappeared. I'm so alone.”

| Original | Fine-tuned |
|---|---|
| Ps.10.1 (0.42) | Ps.62.1 (0.60) |
| Ps.139.15 (0.40) | Ps.142.4-Ps.142.5 (0.53) |
| Ps.86.10 (0.39) | Ps.10.1 (0.52) |
| Ps.102.7 (0.38) | Ps.31.1 (0.52) |
| Ps.119.114 (0.37) | Ps.25.16 (0.51) |

> Fine-tuned top pick, Ps.62.1: My soul rests in God alone. My salvation is from him.

### “I said something cruel to my sister and I can't stop thinking about it.”

| Original | Fine-tuned |
|---|---|
| Ps.39.1 (0.37) | Ps.71.24 (0.53) |
| Ps.142.1 (0.33) | Ps.34.13-Ps.34.14 (0.48) |
| Ps.55.15 (0.33) | Ps.34.13 (0.47) |
| Ps.69.8 (0.33) | Ps.40.11-Ps.40.12 (0.45) |
| Ps.109.2 (0.32) | Ps.109.2-Ps.109.7 (0.44) |

> Fine-tuned top pick, Ps.71.24: My tongue will also talk about your righteousness all day long, for they are disappointed, and they are confounded, who want to harm me.

### “I'm furious. My coworker took credit for my work again.”

| Original | Fine-tuned |
|---|---|
| Ps.5.5 (0.30) | Ps.37.1 (0.45) |
| Ps.71.21 (0.29) | Ps.36.10-Ps.36.12 (0.44) |
| Ps.50.21 (0.29) | Ps.37.1-Ps.37.2 (0.44) |
| Ps.36.10-Ps.36.12 (0.29) | Ps.5.5 (0.43) |
| Ps.120.1 (0.29) | Ps.37.21 (0.42) |

> Fine-tuned top pick, Ps.37.1: Don’t fret because of evildoers, neither be envious against those who work unrighteousness.

### “I have a big exam tomorrow and my chest is tight with nerves.”

| Original | Fine-tuned |
|---|---|
| Ps.77.12 (0.38) | Ps.5.1-Ps.5.12 (0.49) |
| Ps.22.14 (0.32) | Ps.56.11 (0.48) |
| Ps.119.15 (0.31) | Ps.31.24 (0.48) |
| Ps.119.99 (0.30) | Ps.119.50 (0.48) |
| Ps.145.5 (0.28) | Ps.119.15 (0.48) |

> Fine-tuned top pick, Ps.5.1-Ps.5.12: Give ear to my words, Yahweh. Consider my meditation. Listen to the voice of my cry, my King and my God, for I pray to you. Yahweh, in the morning you will hear my voice. In the morning I will lay my requests before you, and will watch expectantly. For you are not a God who has pleasure in wickednes

### “I'm not sure God is even listening anymore.”

| Original | Fine-tuned |
|---|---|
| Ps.40.3 (0.55) | Ps.17.6 (0.62) |
| Ps.66.18 (0.54) | Ps.66.16 (0.60) |
| Ps.115.3-Ps.115.8 (0.48) | Ps.66.18 (0.59) |
| Ps.40.3-Ps.40.4 (0.47) | Ps.62.5 (0.57) |
| Ps.17.6 (0.44) | Ps.147.5 (0.55) |

> Fine-tuned top pick, Ps.17.6: I have called on you, for you will answer me, God. Turn your ear to me. Hear my speech.

### “Peaceful. Had a slow morning coffee and watched the sunrise.”

| Original | Fine-tuned |
|---|---|
| Ps.122.7 (0.41) | Ps.5.3 (0.52) |
| Ps.112.4 (0.40) | Ps.3.5 (0.45) |
| Ps.90.14 (0.40) | Ps.90.14 (0.44) |
| Ps.77.18 (0.39) | Ps.143.8 (0.43) |
| Ps.107.29-Ps.107.30 (0.37) | Ps.130.6 (0.42) |

> Fine-tuned top pick, Ps.5.3: Yahweh, in the morning you will hear my voice. In the morning I will lay my requests before you, and will watch expectantly.

### “My friends have been talking behind my back and it really hurts.”

| Original | Fine-tuned |
|---|---|
| Ps.34.13 (0.36) | Ps.55.12-Ps.55.14 (0.51) |
| Ps.34.13-Ps.34.14 (0.33) | Ps.34.13-Ps.34.14 (0.47) |
| Ps.109.2 (0.30) | Ps.34.13 (0.46) |
| Ps.109.3 (0.30) | Ps.71.24 (0.46) |
| Ps.71.10 (0.28) | Ps.109.2-Ps.109.5 (0.46) |

> Fine-tuned top pick, Ps.55.12-Ps.55.14: For it was not an enemy who insulted me, then I could have endured it. Neither was it he who hated me who raised himself up against me, then I would have hidden myself from him. But it was you, a man like me, my companion, and my familiar friend. We took sweet fellowship together. We walked in God’s

### “The doctor called with test results and I'm scared.”

| Original | Fine-tuned |
|---|---|
| Ps.118.6 (0.32) | Ps.118.6 (0.54) |
| Ps.18.36 (0.26) | Ps.30.2 (0.53) |
| Ps.69.21 (0.24) | Ps.56.11 (0.53) |
| Ps.118.5-Ps.118.6 (0.24) | Ps.34.4 (0.53) |
| Ps.34.4 (0.23) | Ps.56.3-Ps.56.4 (0.50) |

> Fine-tuned top pick, Ps.118.6: Yahweh is on my side. I will not be afraid. What can man do to me?

### “Just numb. Nothing feels like it matters.”

| Original | Fine-tuned |
|---|---|
| Ps.22.14 (0.37) | Ps.4.4-Ps.4.5 (0.52) |
| Ps.119.50 (0.33) | Ps.94.19 (0.50) |
| Ps.51.8 (0.30) | Ps.4.4 (0.50) |
| Ps.52.2 (0.29) | Ps.7.11 (0.50) |
| Ps.128.2 (0.29) | Ps.118.6 (0.50) |

> Fine-tuned top pick, Ps.4.4-Ps.4.5: Stand in awe, and don’t sin. Search your own heart on your bed, and be still. Selah. Offer the sacrifices of righteousness. Put your trust in Yahweh.
