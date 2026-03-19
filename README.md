# Multimodal_news_detector
Third-Grade Project: Multimodal_news_detect

## Dataset
Dataset on /mnt/ssd_1TB/news_dataset/...

## big folders: 
1. data_preparation(crawler&cleaner): 新聞資料集的準備pipeline -> 資料爬蟲、資料清洗程式碼
2. text_intent: 誘導性相關code(不含模型權重)
3. text_aigc: AIGC相關code(不含RoBERTa模型)
4. text_nli: 事實判斷相關code(暫無用)
5. ...(image更新在這)

## 最終整合方式、最終資料集準備(final_decision_dataset)、任務
### 最終整合方法：採用 雙流解耦架構+決策層融合 

利用 雙流解耦架構 [P(AI介入程度)+P(語意判別假新聞程度)] -> 決策層融合 [得到最終分數]

#### 雙流解耦架構
1. P(AI介入程度) (AIGC 流): 
    * P_text_aigc(Text 部分)：取 RoBERTa 預測為 AIGC 的機率
    * P_image_aigc(Image 部分)：P_image_linear和P_image_cbm搭配決策公式之圖片最終AIGC機率
        * P_image_linear: 取 Linear 預測整張圖為 AIGC 的機率
        * P_image_cbm(固定取的數目ex 3): 取 存在物件之cbm產出的異常機率前三名 or 全物件 MaxPooling 前三名 $P_{img\_local} = \max(P_{obj1}, P_{obj2}, \dots, P_{objN})$
    
2. P(語意判別假新聞程度) (語意流):
    * P_text_intent(Text 部分)：取 CB-LLM 針對每種語意輸出的機率($[P_{sem1}, P_{sem2}, \dots, P_{sem12}]$)
    * P_image_intent(Image 部分)：有好的想法可以添加...

#### 決策層融合

方法一：
將上面得到的所有機率，拿去訓練一個 Logistic Regression / Linear 自動分配權重。
$$Final\_Logit = \sum_{i} W_i \cdot P_i + b$$

訓練方法為 把新聞的 Text 和 Image 分別丟進 RoBERTa 和 CBM 模組，得到 15 個機率值拿去餵給 Linear/Regressor。(問題：如果是OWL可能要跑一段時間)

資料準備方法(要有給最終決策層的label: Y=0/1)：
1. 擴充真實對照組 (Y=0)：
    組合 1-1：[真實圖片] + [真實人類文本] $\rightarrow$ 雙流機率皆低。
    組合 1-2：[真實圖片] + [純單純 AI 生成文本 (無誘導)] $\rightarrow$ $P_{text\_aigc}$ 高，但 $P_{sem}$ 低。
    意義：這強迫 Meta-Classifier 明白：「光是看到 AI 痕跡不能直接判死刑，你必須確認它沒有惡意語意。」
    
2. 精確的文本竄改組 (Y=1)：
組合：[真實圖片] + [誘導性 AIGC 文本] $\rightarrow$ $P_{text\_aigc}$ 高，且 $P_{sem}$ 高。
    意義：這時 Meta-Classifier 就會學到，只有當 $P_{text\_aigc}$ 與特定的 $P_{sem}$ (例如煽動、捏造) 同時升高時，才給出 Y=1 的判斷。這能確保你的語意流 CBM 獲得足夠的權重 ($W$)。
    
3. 圖片偽造組 (Image-Manipulated Fake News)
組合：爬取的 [真實新聞文字] + 你生成的 [AIGC 圖片]
Overall Label (Y)：1 (假新聞)
意義：模擬「有圖有真相，但圖是 AI 畫的」的情境。這會教導 Meta-Classifier 信任圖片 Linear 和物件 CBM 的警報。

4. 全面造假組 (Fully Synthetic Fake News)
組合 4-1：[純單純 AI 生成文本 (無誘導)] + [AIGC 圖片]標籤 (Y)：1 (假新聞)特徵表現：$P_{text\_aigc}$ 高，$P_{sem}$ 低，圖片流機率高。意義：這是在教導 Meta-Classifier 確立「圖片造假即全盤皆假」的鐵則。模型會學到，只要圖片流的警報響起，就算文字流的 $P_{sem}$（語意惡意度）很低，整體依然要無條件判斷為 1。
組合 4-2：[誘導性 AIGC 文本] + [AIGC 圖片]標籤 (Y)：1 (假新聞)特徵表現：$P_{text\_aigc}$ 高，$P_{sem}$ 高，圖片流機率高。意義：最極端、最明顯的雙重造假，這是讓模型確立高分天花板的基準資料。

#### 任務：

1. CB-LLM 模型訓練好(確定不混淆或走捷徑預測)
2. 創建好上面最終資料集(要確定圖片有配對到，我記得之前AIGC是id命名和原圖是title命名?)
------
4. 跑過最終資料集的文本pipeline(roberta+cb-llm) 以及圖片pipeline(linear+cbm) 得到用於訓練決策層的metadata(csv)(我們可以分別跑自己的部分再將資訊結合起來) -> 訓練決策層 -> 跑測試(test, train)
5. 架構網站(自動爬蟲、清洗、跑過文本與圖片pipeline得到圖片與文字的資訊，並經由決策層決定分數...+接llm report生成)
6. 做海報

