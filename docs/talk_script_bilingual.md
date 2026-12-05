# 10 分鐘中英文講稿 / Bilingual Talk Script (10 min)

13 頁。每頁先放中文，再放可以直接唸的英文。英文全文約 1,250 字，以每分鐘 130 字計算約 9.5 分鐘，留一點緩衝。
13 slides. Chinese first, then English you can read aloud. The English totals about 1,250 words, roughly 9.5 minutes at 130 words per minute.

---

## 1. Title（0:20）

**中文**
大家好，我們的題目是用 Statcast 資料預測 MLB 每一球的結果。組員是 Wei-Chieh Tseng、Cheng-Lun Lee 和 Yun Chen。

**English**
Hi everyone. Our project is predicting the outcome of every MLB pitch from Statcast data. Our team is Wei-Chieh Tseng, Cheng-Lun Lee, and Yun Chen.

---

## 2. Background and Problem（0:50）

**中文**
每一球投出去，結果只有五種：壞球、好球（看著沒揮）、界外、擊出場內、揮空。我們用了 21 萬球、26 位先發投手、2024 到 2026 三個球季的資料。輸入是球到本壘板當下已知的資訊：球數、比賽狀況、球速和轉速等物理特性、進壘位置，以及前一球。這個問題有兩個難點：類別不平衡，而且有一部分結果取決於打者的決定，而這是資料裡看不到的。

**English**
Every pitch ends in one of five outcomes: a ball, a called strike, a foul, a ball in play, or a swinging strike. We use about 212,000 pitches from 26 starting pitchers over three seasons, 2024 to 2026. Our inputs are everything known when the ball reaches the plate: the count and game state, pitch physics like velocity and spin, the plate location, and the previous pitch. Two things make this hard. The classes are imbalanced, and part of the outcome depends on the batter's decision, which is not in the data.

---

## 3. Methodology（0:50）

**中文**
特徵分成四組：情境、球的物理特性、位置、前一球。最重要的工程特徵是「到好球帶邊緣的帶正負號距離」。模型從最簡單的 majority class、logistic regression、MLP，到 XGBoost、LightGBM，再加上 FT-Transformer，也就是把每個特徵當作一個 token 做 attention。我們用比賽來切訓練和測試，避免同一場比賽同時出現在兩邊；所有補值統計都只用訓練集。評估指標是 accuracy、macro-F1 和 log loss。

**English**
We group our 49 features into four sets: context, pitch physics, location, and the previous pitch. The key engineered feature is the signed distance from the pitch to the edge of the strike zone. Our models go from a majority-class baseline and logistic regression, through an MLP, to XGBoost and LightGBM, plus an FT-Transformer, which treats each feature as a token and applies attention. We split train and test by game, so no game appears on both sides, and we fit every imputation statistic on the training set only. We report accuracy, macro-F1, and log loss.

---

## 4. A Pitfall We Found（1:00）★ 重點 / key slide

**中文**
一開始 LightGBM 有 66% 準確率，看起來很好。但我們拿 2024–25 訓練、2026 測試時，準確率掉到 49%。追查後發現，sz_top 和 sz_bot 這兩欄好球帶上下緣，在打者揮棒時會變成預設值。單用這兩欄，就能以 97% 的準確率判斷打者有沒有揮棒，也就是說它們偷偷洩漏了答案。2026 年 MLB 改成依身高固定的好球帶，洩漏就消失了。我們改用每位打者在訓練集的中位數好球帶，後面所有數字都是修正後的結果。

**English**
Our first LightGBM model reached 66 percent accuracy, which looked great. But when we trained on 2024 and 2025 and tested on 2026, it dropped to 49 percent. We traced it to two columns, sz_top and sz_bot, the top and bottom of the strike zone. When the batter swings, these take a default value. These two columns alone predict swing versus take with 97 percent accuracy, so they were leaking the label. In 2026, MLB switched to a zone based on the batter's height, and the leak disappeared. We replaced them with each batter's median zone from the training set. Every number from here on is leak-free.

---

## 5. Results: Model Comparison（0:40）

**中文**
修正後，樹模型表現最好：準確率 0.58、macro-F1 0.49、log loss 0.98。對比只猜最多類別的 baseline，macro-F1 只有 0.10。不過樹模型只比 MLP 好一點點。所以重點不是誰贏，而是為什麼。

**English**
After the fix, the tree models are best: about 58 percent accuracy, macro-F1 of 0.49, and log loss of 0.98. The majority-class baseline gets a macro-F1 of only 0.10. But the trees beat the MLP by only a small margin. So the interesting question is not which model wins, but why.

---

## 6. Where Is the Error?（0:50）

**中文**
我們把問題拆成兩半：先看打者有沒有揮棒，再看結果。沒揮棒的球，判斷壞球還是好球有 94% 準確率。有揮棒的球，判斷是界外、擊出還是揮空，只有 51%，隨機猜是 38%。右邊的混淆矩陣也一樣：錯誤集中在界外和擊出之間，還有揮空被猜成壞球，也就是打者追打壞球。

**English**
We split the problem in two: did the batter swing, and then what happened. When the batter takes the pitch, ball versus called strike is 94 percent accurate. When the batter swings, foul versus in play versus whiff is only 51 percent, against a 38 percent baseline. The confusion matrix on the right shows the same thing. Most errors are foul versus in play, and swinging strikes predicted as balls, which are chases.

---

## 7. Why It Works (1): Ablation（0:40）

**中文**
我們一組一組加入特徵。只用球數和比賽狀況，macro-F1 是 0.18；加上球的物理特性，0.24；加上位置，直接跳到 0.49。前一球的資訊則沒有任何幫助。好球帶是一個方框，線性模型畫不出方框，所以 logistic regression 落後。

**English**
We add feature groups one at a time. Count and game state alone give a macro-F1 of 0.18. Adding pitch physics brings it to 0.24. Adding location jumps it to 0.49. The previous pitch adds nothing. The strike zone is a box, and a linear model cannot draw a box, which is why logistic regression falls behind.

---

## 8. Why It Works (2): SHAP（0:40）

**中文**
SHAP 的結果和 ablation 一致。五個類別中有四個，最重要的特徵都是到好球帶邊緣的距離。唯一例外是揮空，最重要的是球種：變化球掉到好球帶下方，最容易讓打者揮空。兩好球時打者會保護好球帶，所以 strikes 對 called strike 和 in play 也很重要。

**English**
SHAP agrees with the ablation. For four of the five classes, the top feature is the distance to the zone edge. The exception is the swinging strike, where pitch type matters most: breaking balls that drop below the zone get the most whiffs. The strike count also matters, because with two strikes batters protect the plate.

---

## 9. When It Fails (1): the Zone Edge（0:50）

**中文**
沒揮棒的球，錯誤幾乎都在好球帶邊緣正負 2 吋以內。在那個範圍，裁判判好球的比例只有 34% 到 61%，所以只看位置，錯誤率最低也要大約 35%。我們的模型基本上貼著這條下限。右邊的圖則顯示，看所有球的話，好球帶正中間反而最難猜，因為打者會揮棒，而揮棒後的結果幾乎是擲銅板。

**English**
For taken pitches, almost all errors fall within two inches of the zone edge. In that band, umpires call strikes only 34 to 61 percent of the time, so location alone cannot get below about 35 percent error. Our model tracks that floor closely. The map on the right shows that, across all pitches, the middle of the zone is actually the hardest place, because batters swing there and what happens next is close to a coin flip.

---

## 10. When It Fails (2): Count and Pitch Type（0:40）

**中文**
3 壞 0 好最容易，準確率 86%，因為打者幾乎都不揮。3 壞 2 好和 2 壞 1 好最難，大約 50%，因為打者看到接近的球都會揮。球種方面，指叉球和變速球最難，曲球最容易。

**English**
A three-and-oh count is the easiest, at 86 percent, because batters almost never swing. Full counts and two-and-one counts are the hardest, around 50 percent, because batters swing at anything close. By pitch type, splitters and changeups are the hardest, and curveballs are the easiest.

---

## 11. FT-Transformer vs LightGBM（0:50）

**中文**
FT-Transformer 的準確率 0.575、macro-F1 0.474，略輸 LightGBM，而且訓練時間是 42 倍。兩個模型對 83% 的球給出一樣的預測，把它們平均起來也沒有變好。這代表剩下的錯誤來自資料本身，而不是模型選錯。它輸最多的地方，是好球帶邊緣正負 1 吋內和揮空：神經網路的決策邊界比較平滑，而樹模型的切分正好適合好球帶這種硬邊界。

**English**
The FT-Transformer reaches 57.5 percent accuracy and a macro-F1 of 0.474, slightly below LightGBM, and it takes 42 times longer to train. The two models agree on 83 percent of pitches, and averaging them does not help. That tells us the remaining error comes from the data, not the choice of model. FT-Transformer loses most within one inch of the zone edge and on swinging strikes. A neural network draws a smooth boundary, while tree splits fit the hard edge of the strike zone.

---

## 12. Does It Generalise?（0:40）

**中文**
我們做了兩個壓力測試。用沒看過的投手測試，macro-F1 是 0.469；用 2024–25 訓練、2026 測試，是 0.481，都和主要結果 0.486 很接近。代表模型學到的是球的特性，而不是記住投手。加入投手 ID 也沒有幫助。

**English**
We ran two stress tests. On pitchers the model has never seen, macro-F1 is 0.469. Trained on 2024 and 2025 and tested on 2026, it is 0.481. Both are close to our main result of 0.486. So the model learns what the pitch does, not who threw it. Adding pitcher ID does not help either.

---

## 13. Conclusion and Future Work（0:50）

**中文**
總結三點。第一，樹模型最好，但和 MLP、FT-Transformer 差距不大，而且它們犯的錯誤幾乎一樣。第二，沒揮棒的球已經接近裁判本身的不確定性。第三，揮棒後的結果受限於資料裡沒有打者的資訊。最後一個教訓：一定要檢查特徵是不是在結果發生之後才產生的。未來可以加入打者的揮棒傾向、整個打席的序列模型、裁判 ID，以及先判斷揮棒再判斷結果的階層式模型。謝謝大家。

**English**
Three takeaways. First, tree models are best, but only slightly ahead of the MLP and FT-Transformer, which make almost the same mistakes. Second, for taken pitches we are already close to the umpire's own inconsistency. Third, what happens after a swing is limited by the lack of batter information in the data. And one lesson: always check whether a feature is recorded after the outcome. For future work, we would add batter swing tendencies, a sequence model over the whole at-bat, umpire identity, and a hierarchical model that predicts the swing first. Thank you.

---

## Q&A 準備 / Q&A prep

**Q1. 為什麼不用 batter ID？ / Why not use batter ID?**
- 中文：打者有上千位，大多數只出現幾次，直接用 ID 很容易過擬合。我們改用每位打者的好球帶高度。加入打者的揮棒傾向是未來工作。
- English: There are over a thousand batters, and most appear only a few times, so an ID would overfit. Instead we use each batter's strike-zone height. Adding batter swing tendencies is future work.

**Q2. 為什麼前一球的資訊沒有用？ / Why didn't the previous pitch help?**
- 中文：前一球的影響大部分已經反映在球數上。Ablation 顯示加上去沒有任何增益。
- English: Most of the previous pitch's effect is already captured by the count. Our ablation shows no gain from adding it.

**Q3. 類別不平衡怎麼處理？ / How did you handle class imbalance?**
- 中文：我們不只看 accuracy，而是用 macro-F1 和 log loss 評估。模型輸出的是機率，可以依需求調整門檻。
- English: We don't rely on accuracy alone; we report macro-F1 and log loss. The model outputs probabilities, so thresholds can be tuned for any use case.

**Q4. FT-Transformer 為什麼沒有贏？ / Why didn't the FT-Transformer win?**
- 中文：在表格資料上，樹模型通常仍是很強的基準（Grinsztajn et al., 2022）。這裡最關鍵的訊號是好球帶的方框邊界，正好適合樹的軸對齊切分。另外它在 CPU 上只訓練了 12 個 epoch，結束時還在進步，所以差距可能會再縮小一點。
- English: On tabular data, tree models are still a strong baseline (Grinsztajn et al., 2022). Our key signal is the box-shaped strike zone, which matches axis-aligned tree splits. Also, we trained it for only 12 epochs on CPU and it was still improving, so the gap might shrink a little.

**Q5. 你們怎麼發現洩漏的？ / How did you find the leak?**
- 中文：模型在 2026 球季突然掉很多，但類別比例沒有變。我們把 swing 和 take 拆開看，發現 2026 年揮棒判斷掉到隨機水準，再逐欄檢查，找到 sz_top 和 sz_bot。
- English: Performance collapsed on 2026 even though the class mix had not changed. We split swing versus take and saw swing prediction fall to chance in 2026. Then we checked feature by feature and found sz_top and sz_bot.
