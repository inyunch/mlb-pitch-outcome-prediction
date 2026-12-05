# 10 分鐘中英文講稿 / Bilingual Talk Script (10 min)

共 10 頁，沒有動畫。投影片上只放關鍵字和數字，解釋都在講稿裡。每頁先中文，再放可以直接唸的英文。
10 slides, no animations. Slides show only keywords and numbers; the explanation lives here. Chinese first, then English you can read aloud.

英文約 1,100 字，以每分鐘 130 字計算約 8.5 分鐘，留一點緩衝。 / The English is about 1,100 words, roughly 8.5 minutes at 130 words per minute, leaving some buffer.

---

## 1. Title（0:20）

**中文**
大家好，我們的題目是用 Statcast 資料預測 MLB 每一球的結果。組員是 Wei-Chieh Tseng、Cheng-Lun Lee 和 Yun Chen。

**English**
Hi everyone. Our project is predicting the outcome of every MLB pitch from Statcast data. Our team is Wei-Chieh Tseng, Cheng-Lun Lee, and Yun Chen.

---

## 2. The Problem: Five Ways a Pitch Can End（0:50）

**中文**
每一球到本壘板，打者先決定揮不揮。沒揮的話，結果是壞球或好球；有揮的話，是界外、擊出場內或揮空。圖上的百分比是各類別比例，壞球最多，所以類別不平衡。我們用了 21 萬球、26 位先發投手、三個球季。右上角是關鍵：打者的決定和揮棒時機，資料裡都看不到。所以除了 accuracy，我們也看 macro-F1 和 log loss。

**English**
When a pitch reaches the plate, the batter first decides whether to swing. On a take, the result is a ball or a called strike. On a swing, it is a foul, a ball in play, or a swinging strike. The percentages show the classes are imbalanced: balls are over a third. We use about 212,000 pitches from 26 starters over three seasons. The key catch, top right: the batter's decision and timing are not in the data. So besides accuracy, we report macro-F1 and log loss.

---

## 3. Method: Pipeline and Key Feature（1:00）

**中文**
上面是我們的流程：清理資料、用比賽切分訓練和測試、建立特徵、訓練六個模型，最後做分析。用比賽切分很重要，因為同一場比賽的球彼此相關。所有補值統計也只用訓練集。
下面是最重要的工程特徵。我們先為每位打者建立他的好球帶，再算球到最近邊緣的距離，在好球帶內是負的，在外面是正的。這樣樹模型只要切一刀，不用自己從四個座標學出一個方框。它最後成為 SHAP 最重要的特徵。

**English**
The top row is our pipeline: clean the data, split train and test by game, build features, train six models, and analyze them. Splitting by game matters, because pitches in the same game are correlated, and we compute every statistic on training data only.
The bottom shows our key engineered feature. We rebuild each batter's strike zone, then measure the distance from the ball to the nearest edge: negative inside, positive outside. Now a tree can split once on this number instead of learning a box from four coordinates. It became the top SHAP feature.

---

## 4. A Pitfall: the Zone Columns Leaked the Label（1:10）★ 重點 / key slide

**中文**
資料裡原本有每一球的好球帶上下緣 sz_top 和 sz_bot。但打者揮棒時，這兩個值會變成預設值，結果光用這兩欄就能 97% 判斷有沒有揮棒，等於偷看答案。2026 年 MLB 改成用身高決定好球帶，洩漏消失，模型準確率從 66% 掉到 49%，我們就是這樣發現的。修正方式是改用每位打者在訓練集的中位數好球帶，揮棒判斷在每個球季都穩定在 74%。後面所有數字都是修正後的。

**English**
The raw data has a per-pitch strike-zone top and bottom, sz_top and sz_bot. But when the batter swings, these take a default value, so these two columns alone predict the swing with 97 percent accuracy. They leak the answer. In 2026, MLB switched to a zone based on the batter's height. The leak disappeared, and accuracy fell from 66 to 49 percent. That is how we caught it. Our fix uses each batter's median zone from the training data, and swing prediction is then a stable 74 percent in every season. Every number from here on is leak-free.

---

## 5. Results: Model Comparison（0:40）

**中文**
修正後，從 majority baseline 的 macro-F1 0.10，到 logistic regression 0.44，神經網路 0.47，樹模型最好，0.49。好球帶是方框，線性模型畫不出來，所以 logistic regression 落後。但最上面的差距很小，所以重點是為什麼。

**English**
After the fix, macro-F1 goes from 0.10 for the majority baseline, to 0.44 for logistic regression, 0.47 for the neural networks, and 0.49 for the tree models. The strike zone is a box, and a linear model cannot draw a box, so logistic regression falls behind. But the gap at the top is small, so the real question is why.

---

## 6. Where Is the Error? Split the Problem in Two（1:00）

**中文**
我們把預測拆成兩個階段。整體準確率 58%。第一階段，判斷打者有沒有揮棒，78%。沒揮棒的話，判斷壞球還是好球，有 94%，這主要是裁判和幾何。有揮棒的話，判斷界外、擊出還是揮空，只有 51%，隨機猜是 38%，這取決於打者。右邊的混淆矩陣也看得到：錯誤集中在界外和擊出之間，還有揮空被猜成壞球，也就是打者追打壞球。

**English**
We split the predictions into two stages. Overall accuracy is 58 percent. Stage one, will the batter swing: 78 percent. On a take, ball versus called strike is 94 percent. That is the umpire, mostly geometry. On a swing, foul versus in play versus whiff is only 51 percent, against a 38 percent baseline. That depends on the batter. The confusion matrix shows the same thing: most errors are between foul and in play, plus swinging strikes predicted as balls, which are chases.

---

## 7. Why It Works: Location Carries the Signal（0:50）

**中文**
上面是 SHAP：五個類別裡有四個，最重要的特徵都是到好球帶邊緣的距離。唯一例外是揮空，最重要的是球種，因為掉到好球帶下方的變化球最容易讓打者揮空。下面是 ablation：只有情境是 0.18，加上物理特性 0.24，加上位置直接跳到 0.49，翻倍；前一球沒有幫助。

**English**
On top is SHAP. For four of the five classes, the top feature is the distance to the zone edge. The exception is the swinging strike, where pitch type comes first, because breaking balls diving below the zone get the most whiffs. Below is our ablation. Context alone gives 0.18, pitch physics brings it to 0.24, and location doubles it to 0.49. The previous pitch adds nothing.

---

## 8. When It Fails: Zone Edge and Count（1:00）

**中文**
左邊：沒揮棒的球，錯誤都集中在好球帶邊緣正負 2 吋內。在那裡，裁判判好球的比例只有 34% 到 61%，所以光看位置，錯誤率最低也要約 35%，就是橘色線。我們的模型貼著這條下限，也就是說，剩下的錯誤是裁判本身的不一致。
右邊是依球數的準確率：3 壞 0 好最容易，86%，因為打者幾乎都不揮。3 壞 2 好最難，約 50%，因為打者必須做決定，揮棒後的結果幾乎是擲銅板。

**English**
On the left: for taken pitches, errors pile up within two inches of the edge. There, umpires call strikes only 34 to 61 percent of the time, so location alone cannot beat about 35 percent error. That is the orange line, and our model tracks it. The remaining error is the umpire's own inconsistency.
On the right is accuracy by count. Three-and-oh is the easiest at 86 percent, because batters almost never swing. A full count is the hardest at about 50 percent: the batter has to decide, and what happens after a swing is close to a coin flip.

---

## 9. FT-Transformer and Generalisation（1:00）

**中文**
FT-Transformer 的 macro-F1 是 0.474，LightGBM 是 0.486，而且訓練慢 42 倍。兩個模型 83% 的球預測一樣，代表剩下的錯誤來自資料，不是模型。它輸最多的是好球帶邊緣：神經網路的邊界比較平滑，樹模型的切分比較適合這種硬邊界。
下排是泛化測試：隨機切比賽 0.486，測試沒看過的投手 0.469，用 2024–25 訓練、2026 測試 0.481。三個都很接近，代表模型學的是球本身，不是記住投手。

**English**
The FT-Transformer reaches a macro-F1 of 0.474 versus 0.486 for LightGBM, and takes 42 times longer to train. The two agree on 83 percent of pitches, so the remaining error comes from the data, not the model. It loses most at the zone edge: a neural network draws smooth boundaries, while tree splits fit a hard box.
The bottom row tests generalization: random games give 0.486, pitchers never seen in training give 0.469, and training on 2024 and 2025 then testing on 2026 gives 0.481. All three are close, so the model learns the pitch, not the pitcher.

---

## 10. Conclusion and Future Work（0:50）

**中文**
三個結論：樹模型最好但差距很小；沒揮棒的球已經解決到 94%；揮棒後的結果只有 51%，因為缺少打者資訊。最大的教訓是一定要檢查特徵有沒有洩漏答案。未來可以加入打者傾向、整個打席的序列模型和裁判 ID。謝謝大家。

**English**
Three conclusions. Tree models win, but narrowly. Taken pitches are essentially solved at 94 percent. Swings are not, at 51 percent, because we lack batter information. The biggest lesson: always check your features for leakage. Next, we would add batter tendencies, a sequence model over the at-bat, and umpire identity. Thank you.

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

**Q6. 為什麼用比賽切分，不用隨機切？ / Why split by game instead of at random?**
- 中文：同一場比賽的球彼此相關（同一位投手、同一位裁判、同樣天氣），隨機切會讓測試集太像訓練集，高估表現。
- English: Pitches in the same game are correlated: same pitcher, same umpire, same conditions. A random split would make the test set too similar to training and overstate performance.
