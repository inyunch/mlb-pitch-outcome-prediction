# 10 分鐘講稿與時間分配

總長 10 分鐘，13 頁。括號內是建議時間。

1. **Title**（0:20）介紹題目與組員。

2. **Background and Problem**（0:50）
   每一球投出去，結果是 ball、called strike、foul、in play、swinging strike 五類之一。我們用 Statcast 的 21 萬球、26 位先發投手、2024 到 2026 三季的資料。輸入是球到本壘板當下已知的資訊：球數、比賽狀況、球的物理特性、進壘位置和前一球。難點是類別不平衡，而且有一部分結果取決於打者的決定，資料裡看不到。

3. **Methodology**（0:50）
   四組特徵，其中最重要的工程特徵是「到好球帶邊緣的帶正負號距離」。模型從 majority、logistic regression、MLP，到 XGBoost、LightGBM，再加上 FT-Transformer。資料用比賽切分 80/20，避免同一場的球同時出現在訓練與測試；所有補值統計只用訓練集。指標看 accuracy、macro-F1、log loss。

4. **A Pitfall We Found**（1:00）★ 重點頁
   一開始 LightGBM 有 66% 準確率，但拿 2024–25 訓練、2026 測試時掉到 49%。追查後發現 sz_top/sz_bot 這兩欄在打者揮棒時會變成預設值，單用這兩欄就能 97% 判斷有沒有揮棒。2026 年 MLB 改成依身高固定好球帶，洩漏就消失了。修正方式是用每位打者在訓練集的中位數好球帶。後面所有數字都是修正後的。

5. **Results: Model Comparison**（0:40）
   樹模型最好，macro-F1 0.486、log loss 0.98，比 majority 的 0.104 高很多，但只比 MLP 好一點。重點不是誰贏，而是為什麼。

6. **Where Is the Error?**（0:50）
   把問題拆成兩半：先判斷有沒有揮棒，再判斷結果。沒揮棒時，ball 對 called strike 有 94% 準確率；有揮棒時，foul / in play / whiff 只有 51%，隨機猜是 38%。混淆矩陣也顯示錯誤集中在 foul 和 in play 之間，以及 swinging strike 被猜成 ball（追打壞球）。

7. **Why It Works (1): Ablation**（0:40）
   只用球數和比賽狀況 macro-F1 0.18，加上球的物理特性 0.24，加上位置跳到 0.49，前一球資訊沒有幫助。好球帶是一個方框，線性模型畫不出來，所以 logistic regression 落後。

8. **Why It Works (2): SHAP**（0:40）
   五類裡有四類最重要的特徵都是到好球帶邊緣的距離。唯一例外是 swinging strike，最重要的是球種：變化球掉到好球帶下方最容易讓打者揮空。

9. **When It Fails (1): Zone Edge**（0:50）
   ball 對 called strike 的錯誤幾乎都在好球帶邊緣正負 2 吋內，那裡裁判本身只有 34–61% 判好球，所以光靠位置最多做到約 35% 錯誤率，我們的模型貼著這條下限。右圖：所有球裡，好球帶正中間反而最難猜，因為打者會揮棒。

10. **When It Fails (2): Count and Pitch Type**（0:40）
    3-0 最容易（86%），因為打者幾乎都不揮。3-2 和 2-1 最難（約 50%）。變速球、指叉球最難，曲球最容易。

11. **FT-Transformer vs LightGBM**（0:50）
    看圖說哪些類別 / 球數 / 位置 FT-T 比較好或比較差，以及兩者的一致率與 ensemble 結果。

12. **Does It Generalise?**（0:40）
    換成沒看過的投手，macro-F1 0.469；拿 2024–25 訓練、2026 測試，0.481。代表模型學到的是球的特性，不是記住投手。加入投手 ID 也沒有幫助。

13. **Conclusion**（0:50）
    三個重點：樹模型最好但差距不大；take 這半邊已接近裁判本身的不確定性；swing 這半邊受限於資料裡沒有打者資訊。最後提醒：一定要檢查特徵是不是在結果發生後才產生的。未來工作：打者特徵、at-bat 序列模型、裁判 ID、階層式模型。

## Q&A 可能被問到

- **為什麼不用 batter ID？** 打者有上千位，大多數只出現幾次；我們改用打者的好球帶高度。加入打者的揮棒傾向是未來工作。
- **為什麼 sequence 沒用？** 前一球的資訊已經被球數吸收了大部分，ablation 顯示加上去沒有增益。
- **類別不平衡怎麼處理？** 用 macro-F1 和 log loss 評估，不只看 accuracy；模型輸出機率，可以依需求調整門檻。
- **FT-Transformer 為什麼沒有贏？** 表格資料中樹模型通常仍是強基準（Grinsztajn et al., 2022）。這裡最關鍵的訊號是好球帶的方框邊界，樹的軸對齊切分正好適合。
