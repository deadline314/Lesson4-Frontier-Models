# 第四堂：Frontier AI 模型架構

> 從 Diffusion 到 Sora，從 Transformer 到 Mamba，從 Whisper 到 GPT-4o。
> 一場橫跨影像、語言、語音的架構巡禮。

---

## 1. 課程理念

> **「先建立直覺、理解觀念、再動手實作、最後做出自己的東西」**

這份教材不是論文摘要，也不是 API 教學。我們要做的事情是：

1. **建立直覺**：用比喻、圖像、生活例子讓你「感覺」這個架構為什麼會這樣設計
2. **理解觀念**：拆解架構的核心元件，看清資料流向與訓練方式
3. **動手實作**：每一堂課後都有作業，用 HuggingFace 或 PyTorch 親手摸過一遍
4. **做出自己的東西**：把這些模組像樂高一樣組起來，做你想做的事

學完這門課，你應該能看懂大部分 2024–2026 年的 SOTA 論文摘要，並知道它們在拼接哪些積木。

---

## 課程地圖

```mermaid
mindmap
  root((Frontier AI 模型架構))
    第一堂：影像生成的革命
      Diffusion Model - DDPM
        從噪聲長出圖像
      DETR
        把偵測變成集合預測
      DiT
        Sora 背後的 Transformer
    第二堂：影像理解的進化
      SAM / SAM 2
        可提示分割
      VLM - LLaVA, Qwen-VL
        讓 LLM 長出眼睛
    第三堂：LLM 的效率革命
      MoE
        稀疏激活的專家系統
      Mamba / SSM
        挑戰 Transformer 的線性架構
      RoPE & FlashAttention
        長文本背後的兩大支柱
    第四堂：聲音的世界 + 全局視野
      Whisper
        ASR 的業界標準
      SeamlessM4T
        多語言多任務翻譯
      Audio-LLM - GPT-4o
        端到端聽說
      Google Chirp 3
        USM 路線
      Scaling Law
        為什麼變大就會變聰明
      Multimodality
        把眼睛、耳朵掛到大腦上
```

# 理解影像 - 真的 *理解* 影像

## 2. Diffusion Model — 從噪聲長出圖像

### 直覺建立

想像你拿一張清晰的照片，往上面慢慢撒鹽巴，撒了一千次之後，整張照片變成純粹的雜訊。
**Diffusion 在做的事情，就是「學會把這個過程倒帶回去」**。

倒帶的時候，模型每一步只需要回答一個問題：
> 「這張看起來髒髒的圖，比起一秒前，多了哪些雜訊？」

把預測到的雜訊減掉，圖就乾淨了一點點。重複這個動作幾十次，純雜訊就會變成一張新的圖。

### 兩個關鍵過程

```mermaid
graph LR
    subgraph Forward Process（加噪）
        direction LR
        X0[x₀ 乾淨圖] -->|加噪| X1[x₁]
        X1 -->|加噪| X2[x₂]
        X2 -->|...| XT[x_T 純雜訊]
    end
    subgraph Reverse Process（去噪）
        direction RL
        XT2[x_T 純雜訊] -->|預測噪聲並減去| XTm1[x_{T-1}]
        XTm1 -->|預測噪聲並減去| XTm2[x_{T-2}]
        XTm2 -->|...| X0R[x₀ 生成圖]
    end
    XT -.->|模型學會反轉| XT2
```

**1. Forward Process（加噪 / 訓練資料製造）**

從乾淨圖 $x_0$ 開始，每一步加一點高斯雜訊：

$$x_t = \sqrt{\bar{\alpha}_t}\, x_0 + \sqrt{1 - \bar{\alpha}_t}\, \epsilon, \quad \epsilon \sim \mathcal{N}(0, I)$$

關鍵性質：你**可以一步直接跳到任意 t**，不用真的跑 t 次迴圈。

**2. Reverse Process（去噪 / 模型學習）**

訓練一個神經網路 $\epsilon_\theta(x_t, t)$，輸入帶噪圖和時間步，預測加進去的雜訊。

訓練 loss 簡單到不可思議：

$$\mathcal{L} = \mathbb{E}_{x_0, t, \epsilon} \left[ \| \epsilon - \epsilon_\theta(x_t, t) \|^2 \right]$$

就是 MSE。對，整個 Diffusion Model 的核心 loss 就是 MSE。

```mermaid
sequenceDiagram
    participant D as 資料集
    participant F as Forward Process
    participant M as 去噪網路 ε_θ
    participant L as Loss

    D->>F: 取出乾淨圖 x₀
    Note over F: 隨機取 t ∈ [1, T]
    F->>F: 一步加噪得 x_t
    F->>M: 輸入 (x_t, t)
    M->>L: 預測噪聲 ε_θ(x_t, t)
    Note over L: L = ||ε - ε_θ||² (MSE)
    L->>M: 反向傳播更新參數
```

### 架構選擇：U-Net

DDPM 用 U-Net 當去噪器，因為：
- 影像維度太高，全連接會爆
- U-Net 的 skip connection 能保留高頻細節
- Encoder–Decoder 結構天然適合「輸入一張圖、輸出一張圖」

```mermaid
graph TD
    subgraph "U-Net 結構示意"
        I["輸入 noisy image x_t<br/>64×64×3"] --> E1["↓ Conv Block<br/>64×64×64"]
        E1 --> E2["↓ Downsample<br/>32×32×128"]
        E2 --> E3["↓ Downsample<br/>16×16×256"]
        E3 --> BN["Bottleneck<br/>8×8×512<br/>(+ Self-Attention)"]
        BN --> D3["↑ Upsample<br/>16×16×256"]
        D3 --> D2["↑ Upsample<br/>32×32×128"]
        D2 --> D1["↑ Conv Block<br/>64×64×64"]
        D1 --> O["輸出 predicted noise ε<br/>64×64×3"]
        
        E1 -.->|"Skip Connection"| D1
        E2 -.->|"Skip Connection"| D2
        E3 -.->|"Skip Connection"| D3
    end
```

> **Skip Connection 為什麼重要？**：Encoder 在壓縮圖片時會丟掉高頻細節（邊緣、紋理）。如果 Decoder 只靠 bottleneck 的低頻語意來重建，生成的圖會模糊。Skip connection 直接把 Encoder 各層的高頻資訊「捷徑」傳給 Decoder 對應的層，讓模型既能看到全局結構（來自 bottleneck），也能保留局部細節（來自 skip）。

時間步 $t$ 用 sinusoidal embedding 注入到每一層（類似 Transformer 的位置編碼）。

> **Sinusoidal Embedding 的具體形式**：跟 Transformer 的位置編碼完全相同：$\text{emb}(t) = [\sin(t/10000^{0/d}), \cos(t/10000^{0/d}), \sin(t/10000^{2/d}), ...]$。這個 embedding 經過兩層 MLP 後，加進 U-Net 每一層的 feature map 裡（透過 scale and shift 或直接加法）。模型靠這個知道「現在是去噪的第幾步」，因為第 50 步和第 999 步需要預測的噪聲量完全不同。

### 兩個常見變形

| 變形 | 改了什麼 | 為什麼 |
|---|---|---|
| **DDIM** | 把 Markov chain 改成非 Markov | 採樣可以跳步，1000 步壓到 50 步 |
| **Latent Diffusion (Stable Diffusion)** | 在 VAE 壓縮後的 latent 上做 diffusion | 256×256×3 → 32×32×4，省 48 倍計算 |

```mermaid
graph LR
    subgraph "Latent Diffusion (Stable Diffusion) 架構"
        direction LR
        A["原圖 512×512×3<br/>(786,432 維)"] --> B["VAE Encoder<br/>(預訓練，凍結)"]
        B --> C["Latent 64×64×4<br/>(16,384 維，壓縮 48×)"]
        C --> D["在 Latent 上做 Diffusion<br/>(加噪 / 去噪)"]
        D --> E["去噪後的 Latent"]
        E --> F["VAE Decoder"]
        F --> G["生成圖 512×512×3"]
    end
    
    T["Text prompt"] --> CLIP["CLIP Text Encoder"]
    CLIP --> Cross["Cross-Attention<br/>注入去噪網路"]
    Cross --> D
```

> **為什麼壓縮到 latent 這麼重要？**：假設在 pixel space 做 diffusion（像原始 DDPM），512×512×3 = 786,432 維的向量空間裡做去噪。在 latent space，只要在 64×64×4 = 16,384 維做同樣的事。Self-attention 的 $O(n^2)$ 從 786,432² 降到 16,384²，計算量降了 2,300 倍。而 VAE 的重建品質已經足夠好（LPIPS < 0.03），所以幾乎不損失生成品質。

### 為什麼贏過 GAN？

- 訓練穩定（沒有 mode collapse）
- 多樣性高（採樣有隨機性）
- 條件控制容易（classifier-free guidance）

> **Mode Collapse 是什麼？**：GAN 中 Generator 和 Discriminator 對抗訓練。Mode collapse 是指 Generator 找到了一種「安全策略」——只生成少數幾種看起來真的圖（例如 CIFAR-10 上只生成狗和車），騙過 Discriminator 就好，完全不生成其他類別。Diffusion Model 沒有這個問題，因為它的訓練 loss（MSE）是對每一張訓練圖獨立的噪聲預測，不存在對抗動態。
>
> **Classifier-Free Guidance (CFG)**：推理時同時跑「有條件去噪」和「無條件去噪」，然後用一個 guidance scale $w$ 混合：$\epsilon_{guided} = \epsilon_{uncond} + w \cdot (\epsilon_{cond} - \epsilon_{uncond})$。$w=1$ 時跟正常生成一樣，$w=7.5$（Stable Diffusion 預設）時生成的圖會更「聽話」地符合 prompt，代價是多樣性下降。

代價是慢。但這個慢，後面 DiT 和 Sora 會繼續處理。

### 作業 1

選一題完成：

**A. 動手題**：
用 HuggingFace `diffusers` 套件載入 `stable-diffusion-v1-5`，產生 5 張不同 prompt 的圖，並且：
1. 印出 forward process 中 $t = 0, 250, 500, 750, 999$ 時的雜訊圖（用噪聲調度反推）
2. 比較 `num_inference_steps = 10, 25, 50` 的品質差異

**B. 思考題**：
如果把 forward process 的雜訊從高斯改成均勻分布，訓練還會收斂嗎？loss 要怎麼改？這對最後的生成品質有什麼影響？寫 200 字分析。

---

## 3. DETR — 偵測 = 集合預測

### 直覺建立

傳統物件偵測（Faster R-CNN, YOLO）的工作流程很複雜：
1. 先生 anchor / region proposal
2. 對每個 anchor 分類 + 回歸
3. 跑 NMS 把重疊的框去掉

每一步都是手工設計的 prior，調參調到死。

```mermaid
graph TD
    subgraph "傳統偵測（Faster R-CNN）"
        direction TB
        I1["Image"] --> BB["Backbone (ResNet)"]
        BB --> RPN["RPN: 生成 ~2000 個 region proposals"]
        RPN --> ROI["ROI Pooling / Align"]
        ROI --> CLS["對每個 proposal 分類 + 回歸 bbox"]
        CLS --> NMS["NMS: 去除重疊框<br/>(IoU > 0.5 的只留最高分)"]
        NMS --> OUT1["最終偵測結果"]
    end
    
    subgraph "DETR（端到端）"
        direction TB
        I2["Image"] --> BB2["Backbone + Transformer"]
        BB2 --> DEC["Decoder + Object Queries"]
        DEC --> OUT2["直接輸出 N 組 (class, bbox)<br/>不需要 anchor、不需要 NMS"]
    end
```

> **NMS（Non-Maximum Suppression）為什麼討厭？**：NMS 是一個不可微分的 post-processing 步驟，它有一個需要手調的超參數（IoU threshold，通常 0.5）。如果設太低，把正確的框也刪了；設太高，留下太多重疊框。而且對密集排列的物體（一群人站在一起），NMS 常常刪掉正確的偵測。DETR 的一對一配對天然避免了這個問題。

DETR 的洞見：**為什麼不直接讓 Transformer 一次吐出所有框？**

### 架構：CNN + Transformer + Object Queries

```mermaid
graph TD
    A["Image (H×W×3)"] --> B["CNN backbone (ResNet)"]
    B --> C["Feature map (H/32 × W/32 × C)"]
    C --> D["flatten + positional encoding"]
    D --> E["Token sequence"]
    E --> F["Transformer Encoder（自注意力）"]
    F --> G["Image features"]
    G --> H["Transformer Decoder"]
    Q["N 個 learned object queries"] --> H
    H --> I["N 個輸出向量"]
    I --> J["FFN heads"]
    J --> K["N 組 (class, bbox)"]
```

**N 是固定的**（通常 100），代表「這張圖最多有 100 個物體」。沒有物體的位置就預測 `∅`（no object）。

### 核心創新：Object Queries

Decoder 的輸入不是文字 token，而是 **N 個可學習的向量**。每個 query 自己去問 image features：「我這個位置有什麼東西？」訓練完後，每個 query 會專門化成不同的「偵測習慣」（左上、右下、大物、小物 etc.）。

> **Object Queries 的具體運作**：100 個 query 每個都是 256 維的隨機初始化向量，訓練過程中透過梯度更新。論文中觀察到：query #1 可能「負責」偵測圖片中央的大物體，query #47 可能專門找右下角的小物體。這些 query 在 Decoder 中透過 cross-attention 去「查看」image features，再透過 self-attention 互相協調（避免兩個 query 搶同一個物體）。最後每個 query 的輸出向量經過 FFN 分別預測 (class, bbox)。

```mermaid
sequenceDiagram
    participant OQ as Object Query #5
    participant SA as Self-Attention (100 queries 互看)
    participant CA as Cross-Attention (看 image features)
    participant FFN as FFN Head
    
    Note over OQ: 初始：一個學到的 256-dim 向量<br/>(隱含了「我該看圖的哪裡」的資訊)
    OQ->>SA: 跟其他 99 個 query 互相協調
    SA->>CA: 去 image features 中找我的目標
    CA->>FFN: 得到融合了圖像資訊的表示
    FFN->>FFN: 輸出 (class: cat, 信心: 0.92, bbox: [0.3, 0.2, 0.6, 0.5])
```

### 核心創新：Bipartite Matching Loss

問題：模型吐出 100 個框，但 ground truth 只有 3 個物體，要怎麼算 loss？

DETR 用 **Hungarian Algorithm** 找出「100 個預測 ↔ 3 個真值 + 97 個 ∅」的最佳一對一配對，然後算配對後的 loss。

```mermaid
graph LR
    subgraph "Predictions (100個)"
        P1["Pred 1: cat 0.9<br/>(x1,y1,x2,y2)"]
        P2["Pred 2: dog 0.8<br/>(x1,y1,x2,y2)"]
        P3["Pred 3: cat 0.3<br/>(x1,y1,x2,y2)"]
        P4["Pred 4: ∅ 0.95"]
        Pdots["... (96 個預測 ∅)"]
    end
    
    subgraph "Ground Truth (3個 + 97個∅)"
        GT1["GT 1: cat"]
        GT2["GT 2: dog"]
        GT3["GT 3: person"]
        GT4["∅ × 97"]
    end
    
    P1 -->|"配對 ✓"| GT1
    P2 -->|"配對 ✓"| GT2
    P3 -->|"配對 ✓"| GT3
    P4 -->|"配對 ✓"| GT4
```

> **Hungarian Algorithm 的直覺**：想像一場舞會，100 位男生（predictions）要跟 100 位女生（3 個真實物體 + 97 個「空」）配對。每一組配對都有一個「cost」（class loss + bbox L1 loss + GIoU loss 的組合）。Hungarian Algorithm 在 O(n³) 時間內找到讓「總 cost 最低」的完美配對。這保證了：同一個 GT 物體不會被兩個 prediction 搶著預測，天然避免了重疊框問題。

這個設計天然解決了 NMS 問題：因為一對一配對逼著模型對同一個物體只給一個高信心預測。

### 缺點與後續

- 收斂慢（要 500 epoch）
- 小物體偵測差（因為 feature map 解析度低）

後續：Deformable DETR（稀疏注意力）、DINO（去噪查詢）等改進。

### 為什麼這堂課要講 DETR？

因為它示範了一個重要思想轉變：
> **把任何任務都改寫成「集合預測 + Transformer」**

這個思想之後在 SAM、Sora、LLaVA 都看得到影子。

### 作業 2

**動手題**：
用 HuggingFace `transformers` 載入 `facebook/detr-resnet-50`，丟一張你自己拍的照片進去：
1. 視覺化 100 個 object queries 中**有偵測到東西**的那幾個的 attention map
2. 觀察不同 query 是否真的有「空間偏好」（例如 query #5 都偵測左上角的物體）
3. 改變輸入圖片的解析度，觀察小物體偵測率的變化

---

## 4. DiT — Sora 背後的 Transformer

### 為什麼要替換 U-Net？

U-Net 在 Diffusion 上做得很好，但它有一個致命問題：**不太 scale**。

而 Transformer 已經被 GPT、ViT 證明過：
> **同樣的架構，加參數、加資料、加算力，效果會穩定變好。**

這就是 Scaling Law。Peebles & Xie 在 2022 年問：能不能把 U-Net 換成 Transformer？答案是可以，而且 scaling 性質非常漂亮。

### DiT 架構

```mermaid
graph TD
    A["Latent image (32×32×4)<br/>來自 VAE encoder"] --> B["Patchify (2×2 patch)"]
    B --> C["Token sequence<br/>(256 tokens × dim)"]
    C --> D["+ Positional Embedding"]
    T["Timestep t"] --> E["adaLN-Zero"]
    Cond["Condition (e.g. class label / text)"] --> E
    D --> F["Transformer Block ×N"]
    E --> F
    F --> G["Predicted noise (32×32×4)"]

    style A fill:#e1f5fe
    style G fill:#fff3e0
```

> **具體例子**：以 DiT-XL/2 為例，latent 是 32×32×4（由 Stable Diffusion 的 VAE 壓縮而來），patch size=2 意味著每個 patch 是 2×2×4=16 維，共 (32/2)²=256 個 token。模型有 28 層 Transformer block、hidden dim=1152、16 heads，總共約 675M 參數。

### 關鍵技術：adaLN-Zero

要怎麼把「現在是第 t 步」、「我要生成貓」這些條件注入 Transformer？DiT 比較了三種方式，最後選了 **Adaptive LayerNorm with Zero-init**：

每一層的 LayerNorm 參數 $(\gamma, \beta)$ 由條件向量動態生成。Zero-init 讓模型一開始等同於恆等映射，訓練更穩定。

```mermaid
graph LR
    subgraph 條件注入方式比較
        direction TB
        A["In-context conditioning<br/>把 condition token 跟 image token 串在一起<br/>讓 self-attention 自動融合"]
        B["Cross-attention<br/>像 Stable Diffusion 一樣<br/>額外的 cross-attn layer"]
        C["adaLN-Zero ✓ DiT 選這個<br/>條件動態生成 γ, β, α<br/>控制 LayerNorm 和殘差縮放"]
    end
```

> **adaLN-Zero 的具體運作**：假設條件向量 $c$（由 timestep embedding + class embedding 相加得到），經過一個 MLP 後輸出 6 個向量：$\gamma_1, \beta_1, \alpha_1, \gamma_2, \beta_2, \alpha_2$。其中 $\gamma_1, \beta_1$ 控制 attention 前的 LayerNorm，$\alpha_1$ 控制 attention 輸出的殘差縮放；$\gamma_2, \beta_2, \alpha_2$ 同理控制 FFN。「Zero-init」指的是 MLP 最後一層的 weight 和 bias 初始化為 0，讓 $\alpha$ 一開始=0，所以 Transformer block 一開始的行為=恆等映射（identity），梯度更穩定。

### 從 DiT 到 Sora

```mermaid
graph TD
    subgraph "DiT (2D 圖像)"
        A1["Image"] --> B1["VAE Encoder"]
        B1 --> C1["2D Latent (32×32×4)"]
        C1 --> D1["2D Patches"]
        D1 --> E1["DiT Transformer"]
        E1 --> F1["Predicted noise"]
    end

    subgraph "Sora (3D 影片)"
        A2["Video (T frames)"] --> B2["Spatial-Temporal<br/>VAE Encoder"]
        B2 --> C2["3D Latent (T'×H'×W'×C)"]
        C2 --> D2["Spacetime Patches<br/>(時間+空間一起切)"]
        D2 --> E2["DiT Transformer<br/>+ 3D Positional Encoding"]
        E2 --> F2["Predicted noise"]
    end
```

Sora 把 DiT 從 2D 圖延伸到 3D 時空：
1. 用 spatial-temporal autoencoder 把影片壓成 latent
2. Latent 切成 **spacetime patches**（像 ViT 切 patch，但多了時間軸）
3. DiT 在這些 patches 上做 diffusion
4. 用 3D positional encoding 讓模型支援任意解析度、任意長度

> **Spacetime patches 具體例子**：假設影片壓縮後的 latent 是 16 frames × 32 × 32 × 4，patch size 設為 (2, 2, 2)，意味著每個 patch 覆蓋 2 frames × 2 pixels × 2 pixels = 8 個時空位置，共 (16/2)×(32/2)×(32/2) = 8×16×16 = 2048 個 token。模型在這 2048 個 token 上做 self-attention，自然就能學到「時間上連貫、空間上一致」的生成。

這也是為什麼 Sora 可以生成 1 分鐘的高解析度影片：架構不再卡死輸入大小。

### 直覺：Diffusion + Transformer = 強強聯手

- **Diffusion** 提供：穩定訓練、多樣性、條件控制
- **Transformer** 提供：scaling、長序列、多模態接軌

DiT 是現在所有 SOTA 影像/影片生成的底層。Stable Diffusion 3、Flux、Sora、Stable Video Diffusion 全部都是 DiT 家族。

### 作業 3

**思考題**：
假設你要從零打造一個「3D 物體生成模型」，輸入是文字、輸出是 3D mesh：
1. 你會用 U-Net 還是 Transformer 當 backbone？為什麼？
2. 你的 latent space 要怎麼設計？（提示：3D 資料怎麼壓縮）
3. positional encoding 要怎麼設計？
4. 訓練資料從哪來？

寫一份 1 頁的設計文件，不需要寫程式。

## 4. SAM / SAM 2 — 可提示分割之王

### 直覺建立

過去做分割（segmentation）：每個任務（醫療、衛星、人像）都要訓一個專屬模型，標 mask 也很貴。

SAM 的想法：
> **訓一個基底模型，使用者透過「提示」（點、框、文字）告訴它要分割什麼。**

就像 ChatGPT 之於語言一樣，SAM 想當分割界的基底模型。

### SAM 架構（三大塊）

```mermaid
graph TD
    A["Image (1024×1024)"] --> B["Image Encoder<br/>(ViT-H, 跑一次就行)"]
    B --> C["Image Embedding<br/>(64×64×256)"]

    P["使用者提示<br/>Point / Box / Mask / Text"] --> PE["Prompt Encoder"]
    PE --> PEmb["Prompt Embedding"]

    C --> MD["Mask Decoder<br/>(輕量 2-layer Transformer)"]
    PEmb --> MD

    MD --> Out["3 個候選 Mask + IoU score"]

    style B fill:#e8eaf6
    style MD fill:#e8f5e9
    style Out fill:#fff3e0
```

> **效率的秘密**：Image Encoder（ViT-H）有 632M 參數，處理一張圖需要 ~0.15 秒。但 Mask Decoder 只有 ~4M 參數，推理只需 ~10ms。所以「互動式分割」的體驗是：第一次等 0.15 秒算 image embedding，之後使用者每點一次只要等 10ms，達到即時互動。

### 設計巧思

**1. Image Encoder 跑一次，多次提示零成本**

ViT-H 很大（占 99% 計算），但只要算一次。之後使用者一直點來點去，只跑 mask decoder（毫秒級），所以可以做即時互動。

**2. 預測 3 個候選 mask**

點同一隻貓的尾巴可能指「整隻貓」或「只要尾巴」。SAM 同時輸出 3 個粒度的 mask，使用者可選。

**3. SA-1B 資料集**

11M 張圖、1.1B 個 mask。Meta 用「模型輔助標註」做出來：先用半成品 SAM 標，人工修正，再回去訓 SAM，迭代三輪。

### SAM 2 升級到影片

```mermaid
sequenceDiagram
    participant User as 使用者
    participant F1 as Frame 1
    participant ME as Memory Encoder
    participant MB as Memory Bank
    participant F2 as Frame 2
    participant MA as Memory Attention
    participant MD as Mask Decoder

    User->>F1: 在第一幀點擊物體
    F1->>ME: 第一幀 mask + feature
    ME->>MB: 壓縮存入記憶
    Note over MB: 存最近 N 幀的記憶
    F2->>MA: 當前幀 feature
    MB->>MA: 過去幀的記憶
    MA->>MD: 融合後的 feature
    MD->>F2: 預測當前幀的 mask
    F2->>ME: 當前幀結果也存入記憶
    ME->>MB: 更新 Memory Bank
```

加了三個東西：
- **Memory Encoder**：把過去幀的特徵壓縮存起來
- **Memory Bank**：存最近 N 幀的記憶（論文中 N=6 recent frames + 最多 2 prompted frames）
- **Memory Attention**：讓當前幀去 attend 過去的記憶

效果：你只要在第一幀點一下物體，SAM 2 就能跨整段影片追蹤分割，即使物體被遮擋也能找回。

> **遮擋恢復的機制**：假設物體在 frame 10-15 被另一個物體遮擋。Memory Bank 裡還存著 frame 1-9 的記憶。當物體在 frame 16 重新出現時，Memory Attention 可以跨過遮擋的 frame，直接 attend 到 frame 9 的特徵（那時物體還完整可見），從而恢復追蹤。

Image encoder 換成 **Hiera**（hierarchical MAE），更快也更小。

> **Hiera vs ViT-H**：Hiera 是一種分層式 Vision Transformer，靈感來自 MAE（Masked Autoencoder）。它在不同階段使用不同解析度的 token（類似 CNN 的多尺度特徵），讓模型既能捕捉全局語意也能保留局部細節。相比 SAM 1 用的 ViT-H（632M 參數），Hiera 的參數量更小但速度更快，因為它在早期階段就減少了 token 數量。

### 為什麼這個架構這麼通用？

因為它把分割解構成「圖像理解 + 提示理解 + 兩者融合」三個正交問題。每一塊都可以獨立改進、獨立 scale。

### 作業 4

**動手題**：
裝 `segment-anything-2`，用一張你自己的照片：
1. 試三種提示方式：點、框、多點負樣本
2. 比較 3 個輸出 mask 的差別
3. 用一段短影片，在第一幀點一下，觀察追蹤結果
4. 想一個 SAM 解決不了的分割任務（提示：什麼樣的「物體」邊界很模糊？）

## 5. VLM — 讓 LLM 長出眼睛

### 核心問題

LLM 只懂 text token，視覺編碼器（ViT、CLIP）吐出的是 image embedding。這兩個是不同空間的向量，怎麼接？

### LLaVA 路線：MLP Projector

最簡單也最有效的做法：

```mermaid
graph TD
    A["Image (336×336)"] --> B["CLIP ViT-L/14<br/>(凍結)"]
    B --> C["576 個 image tokens<br/>(1024-dim)"]
    C --> D["MLP Projector<br/>(2 層全連接 + GELU)"]
    D --> E["576 個 image tokens<br/>(4096-dim，對齊 LLM 空間)"]
    
    E --> F["合併"]
    T["Text tokens<br/>(user prompt)"] --> F
    F --> G["LLM (Vicuna / Llama)<br/>[image_tokens][text_tokens]"]
    G --> H["生成回答"]
    
    style D fill:#fff3e0
```

> **576 個 token 怎麼來的？**：CLIP ViT-L/14 的輸入是 336×336 圖像，patch size=14，所以 grid 大小是 336/14=24，共 24×24=576 個 patch，每個 patch 對應一個 image token。這 576 個 token 全部塞進 LLM 的 context window 裡，所以如果 LLM context 是 4096，圖片就已經佔了 14% 的位置。

**訓練分兩階段：**
1. **Pre-training（對齊）**：凍結 ViT 和 LLM，只訓 MLP，用大量「圖+短描述」配對（約 558K 條 CC3M 過濾後的資料）
2. **Instruction tuning**：解凍 LLM 和 MLP（ViT 仍凍結），用 GPT-4 生成的視覺指令資料微調（約 158K 條多輪對話）

**關鍵洞察**：這個 MLP 就是「翻譯器」，把視覺語言翻譯成 LLM 看得懂的語言。

### Qwen-VL 路線：Cross-Attention Resampler

和 LLaVA 不同，Qwen-VL 用「位置感知視覺-語言適配器」（類似 BLIP-2 的 Q-Former）：

```mermaid
graph TD
    A["Image (任意解析度)"] --> B["ViT Encoder"]
    B --> C["大量 image features<br/>(e.g. 1024 個 token)"]
    
    Q["256 個可學習 query tokens"] --> CA["Cross-Attention layers"]
    C --> CA
    
    CA --> D["256 個壓縮後的 visual tokens"]
    D --> E["送入 LLM"]
    
    style Q fill:#fff3e0
    style CA fill:#e8eaf6
```

- 用 256 個可學習 query 去 cross-attend 圖像特徵
- 把任意大小的圖壓成固定長度（256 tokens）
- 顯著減少送進 LLM 的視覺 token 數

> **Cross-Attention Resampler 的直覺**：想像你去一個圖書館（image features = 上千本書），但你只有 256 個筆記格（query tokens）。每個 query 帶著一個「問題」，去圖書館裡找跟自己問題最相關的書來摘要。最後你帶走的是 256 份精煉的筆記，而非上千本原書。好處是 LLM 只需要讀 256 份筆記，壞處是有些細節可能在壓縮過程中丟失。

優點：高解析度圖也不會爆 context；缺點：架構複雜，訓練更難。

### 演進方向

**動態解析度**（Qwen2-VL, DeepSeek-VL2）：
不再固定 224×224，原圖直接切 patch，配合動態位置編碼，模型一張高解析度照片可以「真的看清楚細節」。

**原生多模態**（Gemini, GPT-4o）：
不再「外接視覺」，而是從 pretrain 開始就把圖像 token 和文字 token 混在一起學。

### 三種設計模式比較

| 模式 | 代表 | 優點 | 缺點 |
|---|---|---|---|
| MLP 投影 | LLaVA | 簡單、易訓 | 視覺 token 多，吃 context |
| Cross-Attn Resampler | Qwen-VL, BLIP-2 | token 數可控 | 訓練較複雜 |
| 原生統一 | Gemini, GPT-4o | 真正端到端 | 計算量大 |

### 作業 5

**動手 + 思考混合題**：
用 HuggingFace 載入 `llava-hf/llava-1.5-7b-hf`，餵它一張**圖表**（柱狀圖、散點圖、流程圖都可以），問三個問題：
1. 描述這張圖的內容
2. 找一個圖中具體的數字
3. 從圖中推論一個結論

接著回答：
- 哪一題答得最好？哪一題最差？為什麼？
- 如果要讓 VLM 更會看圖表，你會怎麼改進訓練資料？

# LLM - 文字模型的進化

## 6. MoE — 稀疏激活的專家系統

### 直覺建立

傳統 LLM：每個 token 都會經過全部參數。GPT-3 175B → 每生成一個 token，175B 參數全部算過一次。

MoE 的想法：
> **與其讓所有腦細胞都工作，不如只叫「相關的專家」上工。**

每個 token 只啟動一小部分參數（Mixtral 8×7B：8 個專家中啟動 2 個），總參數 47B 但每個 token 只跑 13B 算力。

### Mixtral 8×7B 架構

把 Transformer block 中的 FFN 換成 MoE Layer：

```mermaid
graph TD
    X["Token x"] --> SA["Self-Attention（共享，全部跑）"]
    SA --> R["Router<br/>(線性層 + softmax)"]
    R -->|"score: 0.6"| E1["Expert 1 (FFN)"]
    R -->|"score: 0.4"| E3["Expert 3 (FFN)"]
    R -.->|"未被選中"| E0["Expert 0"]
    R -.->|"未被選中"| E2["Expert 2"]
    R -.->|"未被選中"| E4["Expert 4"]
    R -.->|"未被選中"| E5["Expert 5"]
    R -.->|"未被選中"| E6["Expert 6"]
    R -.->|"未被選中"| E7["Expert 7"]
    E1 --> WS["加權求和<br/>0.6 × E1(x) + 0.4 × E3(x)"]
    E3 --> WS
    WS --> Out["Output"]

    style E1 fill:#c8e6c9
    style E3 fill:#c8e6c9
    style E0 fill:#eeeeee
    style E2 fill:#eeeeee
    style E4 fill:#eeeeee
    style E5 fill:#eeeeee
    style E6 fill:#eeeeee
    style E7 fill:#eeeeee
```

> **具體的參數計算**：Mixtral 8×7B 中，每層的 Self-Attention 約 ~6.5B 等價參數（所有 token 共享），每個 Expert FFN 約 ~5B 等價參數（8 個 Expert 共 ~40B），加上 embedding 等，總計約 46.7B 參數。但每個 token 只跑 Attention + 2 個 Expert = 6.5B + 2×5B ≈ 12.9B 活化參數，所以推理速度接近一個 13B 模型，但知識容量接近 47B 模型。

**參數帳**：
- 每個專家是一個 FFN，~7B 等價參數
- 8 個專家 + 共享 attention = 47B 總參數
- 每 token 只跑 attention + 2 個專家 ≈ 13B 活化參數

### 三大挑戰

**1. Load Balancing（負載均衡）**

如果 router 老是把 token 送給同一個專家，其他專家就學不到東西（expert collapse）。
解法：加 **auxiliary loss** 鼓勵 router 平均分配。

```mermaid
graph LR
    subgraph "Expert Collapse 問題"
        direction TB
        Bad["❌ 不均衡<br/>Expert 0: 90% tokens<br/>Expert 1-7: 各 1.4% tokens"]
        Good["✓ 均衡<br/>每個 Expert: ~12.5% tokens"]
    end
```

> **Auxiliary Loss 的具體形式**：定義 $f_i$ = 分配給 expert $i$ 的 token 比例，$p_i$ = router 給 expert $i$ 的平均機率。Auxiliary loss = $N \sum_{i=1}^{N} f_i \cdot p_i$，其中 N 是 expert 數。這個 loss 在 $f_i = p_i = 1/N$（完美均衡）時最小。Mixtral 用的 loss coefficient 是 0.01，確保它不會壓過主要的語言建模 loss。

**2. Memory Overhead**

雖然每次只跑 2 個，但 8 個都要放在 VRAM。Mixtral 推理至少要 90GB 顯存。
解法：MoE-offloading（把閒置 expert 放 CPU）、量化（INT4/INT8）。

> **記憶體具體數字**：Mixtral 8×7B 在 FP16 下約需 47B × 2 bytes = 94GB。一張 A100 (80GB) 放不下，至少需要兩張。若用 INT4 量化，可壓到 ~24GB，單張 RTX 4090 (24GB) 剛好能跑。這也是為什麼 MoE 模型量化特別重要。

**3. Communication Cost**

分散式訓練時，token 要被 route 到不同 GPU 上的專家，all-to-all 通訊很貴。

> **Expert Parallelism**：在多 GPU 訓練時，通常用 Expert Parallelism——每張 GPU 放 1-2 個 expert。假設 8 experts 分在 8 張 GPU 上，每個 token 都需要透過 all-to-all 通訊被送到正確的 GPU，算完再送回來。DeepSeek V3 用了 256 個 expert + 每 token 啟動 8 個，如果不做好通訊優化（如 auxiliary-loss-free load balancing），通訊成本會成為瓶頸。

### 為什麼工業界這麼愛 MoE？

- **GPT-4** 傳聞是 8×220B MoE
- **DeepSeek V3** 是 256 個專家、每 token 啟動 8 個
- **Grok-1**、**DBRX**、**Qwen2-MoE** 都是 MoE

因為它讓你**繞過 Chinchilla 瓶頸**：在固定推理算力下，可以塞更多總知識。

### 作業 6

**思考題（必做）**：
寫一個簡單的 MoE Router 實作（用 PyTorch，不用真的訓）：

```python
class SimpleMoE(nn.Module):
    def __init__(self, dim, num_experts=8, top_k=2):
        # TODO: 實作這個
        pass

    def forward(self, x):
        # 1. 算 router logits
        # 2. 取 top-k
        # 3. 跑 top-k 個 experts
        # 4. 加權求和
        return output
```

要求：
1. 寫出完整可跑的 forward
2. 算一下：dim=512, num_experts=8, top_k=2, batch=4, seq=128 時，這個 layer 有多少參數？實際運算量（FLOPs）多少？

---

## 7. Mamba / SSM — 挑戰 Transformer 的線性架構

### Transformer 的痛點

Self-attention 的計算量是 $O(n^2)$，記憶體也是 $O(n^2)$。處理 100k token 時：
- FLOPs 變天文數字
- KV cache 吃光顯存

我們需要一個「線性複雜度」但「記得長期依賴」的架構。

### State Space Model（SSM）的根

控制理論的老朋友，連續時間動力系統：

$$h'(t) = A\,h(t) + B\,x(t), \quad y(t) = C\,h(t)$$

把它離散化（Zero-Order Hold）後：

$$h_t = \bar{A}\, h_{t-1} + \bar{B}\, x_t, \quad y_t = C\, h_t$$

這就是一個 RNN！但因為 $\bar{A}, \bar{B}, C$ 是「結構化」的（HiPPO 初始化），可以等效轉成 convolution kernel，在訓練時平行算。

```mermaid
graph TD
    subgraph "訓練模式：像 CNN（平行）"
        direction LR
        X1["x₁"] --> K["Convolution Kernel<br/>(由 A, B, C 計算得到)"]
        X2["x₂"] --> K
        X3["x₃"] --> K
        Xn["x_n"] --> K
        K --> Y["y₁, y₂, ..., y_n<br/>(全部一次算完)"]
    end
    
    subgraph "推理模式：像 RNN（線性）"
        direction LR
        I1["x₁"] --> S1["h₁ = Āh₀ + B̄x₁"]
        S1 --> O1["y₁ = Ch₁"]
        I2["x₂"] --> S2["h₂ = Āh₁ + B̄x₂"]
        S2 --> O2["y₂ = Ch₂"]
        S1 --> S2
    end
```

> **為什麼能轉成 Convolution？**：展開遞推式：$y_1 = C\bar{B}x_1$，$y_2 = C\bar{A}\bar{B}x_1 + C\bar{B}x_2$，$y_3 = C\bar{A}^2\bar{B}x_1 + C\bar{A}\bar{B}x_2 + C\bar{B}x_3$... 可以看出 $y = \bar{K} * x$，其中 kernel $\bar{K} = (C\bar{B}, C\bar{A}\bar{B}, C\bar{A}^2\bar{B}, ...)$。只要 $A, B, C$ 是固定的（不依賴 input），就能預先計算 $\bar{K}$，用 FFT 做 O(n log n) 的卷積。

> **訓練時像 CNN（平行），推理時像 RNN（線性）。**

這個是 S4 模型的核心 trick。

> **HiPPO 是什麼？**：HiPPO（High-order Polynomial Projection Operators）是一種特殊的矩陣 A 的初始化方式，來自控制理論。它讓 state $h_t$ 能最優地「壓縮」歷史輸入的資訊——具體來說，$h_t$ 的前 N 個分量是過去所有輸入的 Legendre 多項式展開係數。效果是：不像普通 RNN 的記憶會指數衰減，HiPPO 初始化的 SSM 對長距離歷史的記憶能力好得多。

### Mamba 的關鍵突破：Selective Scan

S4 的問題：$\bar{A}, \bar{B}$ 是固定的，不依賴輸入內容，所以模型「記性平均」，不會主動「忘記不重要的東西」。

Mamba（S6）的修正：
> **讓 $\bar{B}, C, \Delta$ 變成輸入 $x_t$ 的函數**

這就是 **selective**。每個 token 走過時，模型會根據自己內容決定：
- 我重要嗎？$\bar{B}$ 大 → 我要進到 state 裡
- 我該被記住嗎？$\bar{A}$ 接近 1 → state 保留我
- 該被忘記？$\bar{A}$ 接近 0 → 過去的 state 被 reset

```mermaid
sequenceDiagram
    participant T1 as Token: "The"
    participant T2 as Token: "capital"
    participant T3 as Token: "of"
    participant T4 as Token: "France"
    participant T5 as Token: "is"
    participant State as Hidden State h

    T1->>State: B 小 → 不太重要，輕微寫入
    Note over State: h ≈ 淡淡記得 "The"
    T2->>State: B 中等 → 寫入
    Note over State: h 記住了 "capital"
    T3->>State: B 小 + A≈1 → 保留舊記憶，"of" 本身不重要
    T4->>State: B 大！→ "France" 是關鍵資訊，強力寫入
    Note over State: h 主要記住 "capital of France"
    T5->>State: B 小 → "is" 不重要，但 A≈1 保留舊 state
    Note over State: 等待回答時，state 仍記得 "capital of France"
```

> **$\Delta$（delta / step size）的角色**：$\Delta$ 控制離散化的步長。$\Delta$ 大的時候，$\bar{A} = \exp(\Delta A)$ 中 $\Delta A$ 更大，$\bar{A}$ 更接近 0（遺忘更多舊 state），$\bar{B} = (\Delta A)^{-1}(\exp(\Delta A)-I)\Delta B$ 也更大（寫入更多新資訊）。反之 $\Delta$ 小時，模型傾向保留舊 state。Mamba 讓 $\Delta$ 依賴輸入，等於讓模型自己決定「這一步要多大程度地刷新記憶」。

### Mamba Block 結構

```mermaid
graph TD
    X["Input x"] --> LP1["Linear projection<br/>(擴展 channel，dim → 2×dim)"]
    LP1 --> Branch1["Branch A"]
    LP1 --> Branch2["Branch B (Gate)"]
    
    Branch1 --> Conv["1D Conv<br/>(kernel=4, 短距特徵)"]
    Conv --> Silu["SiLU 活化"]
    Silu --> SSM["Selective SSM<br/>(核心：B,C,Δ 依賴輸入)"]
    
    Branch2 --> Silu2["SiLU"]
    
    SSM --> Gate["Gating (element-wise multiply)"]
    Silu2 --> Gate
    
    Gate --> LP2["Linear projection<br/>(縮回原 dim)"]
    LP2 --> Out["Output"]
    
    style SSM fill:#fff3e0
```

> **Selective 的直覺**：想像你在聽一場演講，大腦會自動過濾掉「嗯」、「啊」這些無意義的填充詞，但當講者說出關鍵結論時，你會特別記住。Mamba 的 Selective Scan 做的就是同一件事：$\bar{B}$ 決定「這個 token 要不要寫入記憶」，$\bar{A}$ 決定「舊的記憶要保留多少」。兩個都是 input-dependent，所以模型能學會根據內容動態決定記什麼、忘什麼。

### 與 Transformer 對比

```mermaid
graph LR
    subgraph "Transformer Self-Attention"
        direction TB
        T1["每個 token 看所有其他 token"]
        T2["KV cache 隨序列長度線性增長"]
        T3["精確檢索任意位置 ✓"]
    end
    
    subgraph "Mamba Selective SSM"
        direction TB
        M1["每個 token 只更新固定大小 state"]
        M2["State 大小固定，不隨序列長度增長"]
        M3["靠 state 壓縮記住歷史<br/>(有損壓縮)"]
    end
```

| 項目 | Transformer | Mamba |
|---|---|---|
| 時間複雜度 | $O(n^2)$ | $O(n)$ |
| 記憶體（推理時 KV cache）| $O(n)$ | $O(1)$（state 大小固定）|
| 平行訓練 | ✓ | ✓（hardware-aware parallel scan）|
| 長文本 | 慢且吃記憶 | 快且省記憶 |
| 上下文檢索精度 | ★★★★★ | ★★★（弱於 Attention）|

> **為什麼 Mamba 的檢索能力弱於 Transformer？**：想像你讀了一本 100 頁的書（100k tokens），然後有人問你「第 37 頁第 2 行寫了什麼？」。Transformer 可以透過 attention 直接「翻到」KV cache 中 position 37 的向量，精確取出——因為所有歷史都完整保存。但 Mamba 只有一個固定大小的 state（通常 16-64 維 × hidden dim），100 頁的內容全部被壓縮在這個 state 裡，就像你讀完整本書但只能記住一頁筆記——你記得大方向和重點，但具體的第 37 頁內容可能已經模糊了。

### 現況

```mermaid
graph TD
    subgraph "Hybrid Architecture 趨勢 (80% Mamba + 20% Attention)"
        direction LR
        L1["Layer 1: Mamba"] --> L2["Layer 2: Mamba"]
        L2 --> L3["Layer 3: Mamba"]
        L3 --> L4["Layer 4: Mamba"]
        L4 --> L5["Layer 5: Attention ⚡"]
        L5 --> L6["Layer 6: Mamba"]
        L6 --> L7["Layer 7: Mamba"]
        L7 --> L8["Layer 8: Mamba"]
        L8 --> L9["Layer 9: Mamba"]
        L9 --> L10["Layer 10: Attention ⚡"]
    end
```

- **Mamba-2**、**Jamba**（混合 Mamba + Transformer）、**Falcon Mamba** 已商用
- 但純 Mamba 在「需要精確檢索特定 token」的任務上仍輸 Transformer
- **趨勢**：Hybrid（80% Mamba + 20% Attention layer）

> **Jamba 的具體設計**（AI21 Labs, 2024）：52B 總參數，每 8 層中有 1 層是 Attention + MoE、其餘 7 層是 Mamba。這樣大部分計算是 O(n) 的 Mamba，只有少數關鍵層用 O(n²) 的 Attention 來做精確檢索。實測 256k context 下，吞吐量比純 Transformer 快 3×，記憶體省 8×，但在 needle-in-a-haystack 等檢索任務上仍能保持高準確率（因為那少數幾層 Attention 夠用了）。

### 作業 7

**思考 + 視覺化題**：
畫一張**對比圖**，比較 Transformer 和 Mamba 處理長度 1k、10k、100k token 時：
1. FLOPs 增長曲線
2. 記憶體需求曲線
3. 推理時延曲線（KV cache vs. constant state）

可以用紙筆畫、可以用 matplotlib，不用真的跑模型，估算即可。並寫 200 字解釋為什麼 Mamba 還沒完全取代 Transformer。

## 8. RoPE & FlashAttention — 長文本的兩大支柱

### 為什麼這兩個放在一起？

Llama 3 能處理 128k context，靠的不只是「架構好」。RoPE 解決「位置怎麼編碼到很長」，FlashAttention 解決「計算怎麼跑得動」。兩者缺一不可。

### RoPE：把位置變成旋轉

#### 直覺

絕對位置編碼（原始 Transformer）的問題：訓練時看過 0–2048，遇到 5000 就外推失敗。

RoPE 的洞見：
> **不要直接編碼「絕對位置」，而是讓 attention 的內積自然反映「相對距離」。**

#### 怎麼做

把 query 和 key 向量切成 2 維一組，每組視為複平面上的點。位置 $m$ 的 token 把它的 query 旋轉角度 $m\theta$：

$$q_m = R_m\, q, \quad k_n = R_n\, k$$

然後內積：

$$q_m \cdot k_n = q^\top R_m^\top R_n\, k = q^\top R_{n-m}\, k$$

**內積結果只依賴 $n-m$（相對位置）**。位置資訊內建在 attention 計算裡，不增加任何參數。

```mermaid
graph LR
    subgraph "RoPE 旋轉示意（以 2D 為例）"
        direction TB
        A["Token at position m<br/>query = (q₁, q₂)"] --> B["旋轉 m×θ 角度"]
        B --> C["q_m = (q₁cos(mθ) - q₂sin(mθ),<br/>q₁sin(mθ) + q₂cos(mθ))"]
    end
```

> **具體例子**：假設 hidden dim=128，切成 64 組 2D 向量。每組有自己的頻率 $\theta_i = 10000^{-2i/128}$。第 0 組頻率最高（$\theta_0=1$），旋轉很快，捕捉短距離依賴；第 63 組頻率最低（$\theta_{63}≈0.00001$），旋轉極慢，捕捉長距離依賴。這就像時鐘：秒針轉得快看近處，時針轉得慢看遠處。位置差 1 時第 0 組旋轉了 57.3°，但第 63 組只旋轉了 0.00057°，所以高頻組區分鄰居、低頻組區分遠處。

#### 為什麼能外推到超長

只要在推理時把 base frequency 變大（NTK scaling、YaRN），同一個訓在 4k 的模型可以推到 128k+ 不崩。

> **NTK scaling 的直覺**：原始 RoPE 的 base frequency 是 10000，如果模型只訓過 4096 position，第 0 組的 token 在 position 4096 已經轉了 4096 弧度（650 圈）。現在要外推到 128k，直接用 position 128000 的話，旋轉太多圈會導致「纏繞」（wrap around），模型沒見過這種 pattern。NTK scaling 把 base 從 10000 增大到例如 1000000，等效於降低旋轉速度，讓 position 128k 的旋轉角度跟原本 4k 差不多——模型以為自己還在看 4k 以內的相對距離。
>
> **YaRN（Yet another RoPE extensioN）** 更進一步：不是所有頻率組都均勻縮放，而是高頻組保持不變（它們負責短距離，不需要外推）、低頻組做 NTK scaling（它們負責長距離）。這樣短距離的精度不受影響，長距離又能外推。

Llama, Mistral, Qwen, GPT-NeoX 全部都用 RoPE。

### FlashAttention：IO-Aware 的注意力

#### 痛點

標準 attention 算法：
```
S = QK^T          # (n × n)，寫入 HBM
P = softmax(S)    # (n × n)，寫入 HBM
O = PV            # (n × d)，寫入 HBM
```

問題在哪？$n × n$ 的 attention matrix 要寫入 GPU 主記憶體（HBM），讀寫量爆炸。當 n=8192，這個矩陣是 256MB 等級。

> **具體的 IO 計算**：以 seq_len=8192, head_dim=64 為例。標準 attention 的 HBM 讀寫量：讀 Q,K,V (3×8192×64×2 bytes = 3MB) + 寫 S (8192²×2 bytes = 128MB) + 讀 S 做 softmax (128MB) + 寫 P (128MB) + 讀 P,V (128MB+1.5MB) + 寫 O (1MB)。**總共 ~516MB 的 HBM IO**。而計算量只有 ~8.6 GFLOPs。在 A100 上，計算 8.6 GFLOPs 只要 0.028ms，但讀寫 516MB 要 0.34ms——**IO 是計算的 12 倍瓶頸**。FlashAttention 把 IO 降到 ~6MB（幾乎只讀 Q,K,V 和寫 O），加速 50× IO。

#### 關鍵洞察：GPU 記憶體階層

```mermaid
graph TD
    subgraph "GPU 記憶體金字塔"
        SRAM["SRAM (Shared Memory)<br/>~20MB，19 TB/s 頻寬<br/>⚡ FlashAttention 在這裡算"]
        HBM["HBM (High Bandwidth Memory)<br/>40-80GB，1.5-3.35 TB/s 頻寬<br/>🐌 標準 attention 在這裡算"]
        DRAM["CPU DRAM<br/>512GB+，12.8 GB/s 頻寬"]
    end
    
    SRAM --> |"~13× 頻寬差距"| HBM
    HBM --> |"~260× 頻寬差距"| DRAM
```

> **為什麼是 IO-bound 而非 compute-bound？**：以 A100 GPU 為例，它有 312 TFLOPS 的算力，但 HBM 頻寬只有 2 TB/s。做 attention 時，實際的矩陣乘法很快就算完了，但把 $n×n$ 的中間矩陣寫回 HBM 再讀出來的時間，遠超計算時間本身。這就是為什麼 FlashAttention 的核心改進是「減少讀寫次數」而非「減少運算量」——它的 FLOPs 其實跟標準 attention 一樣多！

#### Tiling + Online Softmax

```mermaid
sequenceDiagram
    participant HBM as HBM (主記憶體)
    participant SRAM as SRAM (快取)
    participant Compute as 運算單元

    Note over HBM: Q, K, V 完整矩陣存在這裡
    
    HBM->>SRAM: 載入 Q 的第 1 塊 + K 的第 1 塊 + V 的第 1 塊
    SRAM->>Compute: 算 S_11 = Q_1 × K_1^T
    Compute->>SRAM: 算 partial softmax，記錄 max₁, sum₁
    Compute->>SRAM: 算 O_1 = softmax(S_11) × V_1
    
    HBM->>SRAM: 載入 K 的第 2 塊 + V 的第 2 塊
    SRAM->>Compute: 算 S_12 = Q_1 × K_2^T
    Compute->>SRAM: 用 online softmax 更新 max, sum
    Compute->>SRAM: 修正 O_1 並累加新結果
    
    SRAM->>HBM: 全部 K/V 塊跑完後，才把最終 O_1 寫回
    Note over HBM: 從不寫入完整 n×n attention matrix！
```

FlashAttention 把 Q, K, V 切成小塊（tile），一次載入一塊到 SRAM 算 attention，**從不把完整的 $n × n$ 矩陣寫回 HBM**。

但 softmax 需要全部值才能歸一化怎麼辦？用 **online softmax**：
- 算第一塊時，記錄當前的 max 和 sum
- 算第二塊時，用新的 max 重新調整前面的結果

> **Online Softmax 具體步驟**：
> 假設要算 softmax([a, b, c, d])，但一次只能看到 2 個值：
> 1. 先算 [a, b]：max₁=max(a,b)，sum₁=e^(a-max₁)+e^(b-max₁)
> 2. 再看 [c, d]：max₂=max(max₁, c, d)
> 3. 修正：sum₁' = sum₁ × e^(max₁-max₂)（舊的要用新 max 重新縮放）
> 4. 新 sum = sum₁' + e^(c-max₂) + e^(d-max₂)
> 5. 最終結果跟一次算完的完全一致（exact, 不是近似）

數學上等價於完整 attention（**exact**，不是近似），但速度快 2–4×、記憶體從 $O(n^2)$ 降到 $O(n)$。

#### 影響

- 訓練 GPT-2 快 7.6 倍
- 讓 16k–64k context 訓練變可行
- 現在所有主流框架（PyTorch SDPA、vLLM、TGI）都內建

FlashAttention-2、FlashAttention-3 又進一步優化，但核心思想沒變。

### 作業 8

**閱讀 + 實作題**：
讀 FlashAttention 論文 Algorithm 1（forward pass，約 20 行 pseudocode）。

1. 用 numpy 實作一個「不管效率、但邏輯正確」的 tiled attention（block size 自訂）
2. 跟 `torch.nn.functional.scaled_dot_product_attention` 的結果比對誤差（< 1e-5 才算過）
3. 用 50 字解釋：為什麼這個演算法能省記憶體？

# 聲音的世界 + 全局視野

## 9. Whisper — ASR 的業界標準

### 為什麼 Whisper 這麼強？

不是因為架構創新，而是因為**訓練資料規模 + 弱監督**。

#### 核心做法

OpenAI 從網路爬了 **68 萬小時** 帶字幕的音訊（podcast、YouTube、有聲書），不做嚴格清洗，直接拿來訓。

> 「在足夠大的弱監督資料上，模型學會了對標籤雜訊的魯棒性。」

這句話也是當代深度學習的核心信條。

### 架構：標準 Encoder–Decoder Transformer

```mermaid
graph TD
    A["Audio (任意長度)"] --> B["切成 30 秒 chunks"]
    B --> C["Log-Mel Spectrogram<br/>(80 mel bands × 3000 frames)"]
    C --> D["2 層 Conv1D<br/>(stride=2, 下採樣到 1500 frames)"]
    D --> E["Encoder Transformer<br/>(12-32 層 self-attention)"]
    E --> F["Audio Embeddings"]
    
    F --> G["Decoder Transformer<br/>(cross-attend audio embeddings)"]
    SP["Special token prompt<br/>e.g. ⟨startoftranscript⟩⟨en⟩⟨transcribe⟩"] --> G
    G --> H["Text tokens (BPE)"]

    style C fill:#e1f5fe
    style F fill:#e8eaf6
    style H fill:#e8f5e9
```

> **Log-Mel Spectrogram 是什麼？**：把音訊波形（時間域）透過短時傅立葉變換（STFT）轉成頻譜圖（時間×頻率），然後用 Mel 濾波器組把頻率軸壓縮成 80 個 bin（人耳對低頻更敏感，Mel scale 反映這一點），最後取 log。30 秒音訊在 16kHz 取樣率下有 480,000 個 sample，經過 STFT（window=400, hop=160）得到 3000 frames × 80 bands 的矩陣，這就是模型的輸入。

### 神來一筆：用特殊 token 統一多任務

Decoder 一開始的 prompt 是一串 special token：

```
<|startoftranscript|> <|en|> <|transcribe|> <|notimestamps|> ...
```

不同的 token 組合代表不同任務：
- `<|en|> <|transcribe|>`：英文轉寫
- `<|ja|> <|translate|>`：日文 → 英文翻譯
- `<|en|>` 不指定 → 模型先做語言識別

```mermaid
graph TD
    SOT["⟨startoftranscript⟩"] --> LANG["語言 token<br/>⟨en⟩ / ⟨zh⟩ / ⟨ja⟩ / ..."]
    LANG --> TASK["任務 token<br/>⟨transcribe⟩ or ⟨translate⟩"]
    TASK --> TS["時間戳選項<br/>⟨timestamps⟩ or ⟨notimestamps⟩"]
    TS --> DEC["開始自回歸生成文字"]
    
    subgraph "任務範例"
        E1["英文 ASR：⟨sot⟩⟨en⟩⟨transcribe⟩⟨notimestamps⟩"]
        E2["日→英翻譯：⟨sot⟩⟨ja⟩⟨translate⟩⟨notimestamps⟩"]
        E3["語言偵測：⟨sot⟩ → 模型預測下一個語言 token"]
        E4["帶時間戳：⟨sot⟩⟨en⟩⟨transcribe⟩⟨timestamps⟩<br/>→ ⟨0.00⟩ Hello ⟨2.34⟩ world ⟨3.56⟩"]
    end
```

> **為什麼這個設計如此優雅？**：傳統做法是每個任務訓一個模型頭（multi-head），或用一個 task ID 向量。Whisper 直接把任務說明放在 decoder 的 prompt 裡——這跟我們現在用 ChatGPT 的 system prompt 是完全相同的思想！模型不需要特殊架構，只要看到不同的起始 token 序列，就知道要做不同的事。這在 2022 年（GPT-3.5 之前）就體現了 in-context learning 的思想。

**一個模型，一套架構，做完語言偵測、轉寫、翻譯、時間戳預測。** 這就是 Whisper 的設計優雅。

### Large-v3 的微調

- 80 → 128 mel bins
- 訓練資料：1M 小時人標 + 4M 小時 Whisper-v2 偽標
- 多語言錯誤率比 v2 降 10–20%

### Whisper 的限制

- 只能 30 秒一段（用 sliding window 處理長音訊）
- 不知道情緒、不知道誰在說
- 即時延遲較高（不是為串流設計）

---

## 10. SeamlessM4T — 統一語音與翻譯

Meta 想做出「Babel Fish」：任何語言對任何語言，文字↔語音任意組合。

### 支援的任務（一個模型搞定）

```mermaid
graph LR
    subgraph "Input"
        S["Speech 🎤"]
        T["Text 📝"]
    end
    
    subgraph "SeamlessM4T"
        Model["統一模型"]
    end
    
    subgraph "Output"
        OS["Speech 🔊"]
        OT["Text 📄"]
    end
    
    S -->|"ASR"| Model
    S -->|"S2TT"| Model
    S -->|"S2ST"| Model
    T -->|"T2TT"| Model
    T -->|"T2ST"| Model
    
    Model -->|"ASR, S2TT, T2TT"| OT
    Model -->|"S2ST, T2ST"| OS
```

- ASR（語音轉文字）：例如英文語音 → 英文文字
- S2TT（語音→文字翻譯）：例如中文語音 → 英文文字
- T2TT（文字→文字翻譯）：例如法文文字 → 日文文字
- T2ST（文字→語音翻譯）：例如英文文字 → 西班牙文語音
- S2ST（語音→語音翻譯）：例如中文語音 → 英文語音（不經過任何文字中間表示）

### UnitY 架構

```mermaid
graph TD
    SI["Speech input"] --> WE["w2v-BERT 2.0 Encoder"]
    WE --> SE["Speech embeddings"]
    
    TI["Text input"] --> NE["NLLB Encoder"]
    NE --> TE["Text embeddings"]
    
    SE --> SS["Shared Semantic Space<br/>(兩種 encoder 對齊到同一空間)"]
    TE --> SS
    
    SS --> SD["Shared Decoder"]
    
    SD --> TO["Text output<br/>(ASR, S2TT, T2TT)"]
    SD --> T2U["T2U Decoder<br/>(text → discrete speech units)"]
    T2U --> HG["HiFi-GAN Vocoder"]
    HG --> SO["Speech output<br/>(T2ST, S2ST)"]
    
    style SS fill:#e8eaf6
    style TO fill:#e8f5e9
    style SO fill:#fff3e0
```

> **什麼是 discrete speech units？**：HuBERT / w2v-BERT 等自監督語音模型學到的語音表示，經過 k-means clustering 後量化成離散的「語音 token」（類似文字的 BPE token，但代表的是音素級別的語音片段）。例如一段 1 秒的語音可能被量化成約 50 個 unit。T2U Decoder 的任務就是從文字語意預測這些 unit 序列，然後 HiFi-GAN 把 unit 序列轉成連續波形。

**核心思想**：讓語音和文字共用同一個語意空間，下游任務只是不同的 decoder head。

### 對比 Whisper

| 維度 | Whisper | SeamlessM4T |
|---|---|---|
| 主要任務 | ASR + EN 翻譯 | 5 種任務全包 |
| 輸出語音 | ✗ | ✓（HiFi-GAN）|
| 語言數 | 99 | ~100 |
| 端到端 S2ST | 需要外接 TTS | 原生支援 |

---

## 11. Audio-LLM — GPT-4o 的「直接聽」

### Voice Mode 1.0（GPT-3.5/4 時代）

```mermaid
graph LR
    A["Audio in"] --> B["Whisper<br/>(ASR)"]
    B --> C["Text"]
    C --> D["GPT-4"]
    D --> E["Text"]
    E --> F["TTS"]
    F --> G["Audio out"]
    
    style B fill:#ffcdd2
    style D fill:#ffcdd2
    style F fill:#ffcdd2
```

問題：
- 延遲 2.8–5.4 秒
- 中間轉文字會丟失情緒、語氣、笑聲、多人對話
- 模型「聽不到」音訊，只看到文字

### GPT-4o 的革命

> **單一神經網路端到端處理 text + audio + image**

```mermaid
graph TD
    AI["Audio in"] --> AE["Audio Encoder"]
    AE --> AT["Audio tokens"]
    
    TI["Text in"] --> TK["Tokenizer"]
    TK --> TT["Text tokens"]
    
    II["Image in"] --> VE["Vision Encoder"]
    VE --> IT["Image tokens"]
    
    AT --> TR["統一 Transformer<br/>(所有 token 混在一起)"]
    TT --> TR
    IT --> TR
    
    TR --> OAT["Output audio tokens"]
    TR --> OTT["Output text tokens"]
    
    OAT --> AD["Audio Decoder"]
    AD --> AO["Audio out"]
    OTT --> TO["Text out"]
    
    style TR fill:#e8eaf6
```

延遲降到 232–320 ms，跟人類對話速度一樣。模型可以：
- 聽出「你好像很累」
- 用唱歌、笑聲回應
- 同時看你的螢幕、聽你說話、回你話

> **為什麼端到端這麼重要？**：在 cascade 架構中，Whisper 把「哈哈好啦你真的很煩欸」轉成純文字後，笑聲（哈哈）、語氣（撒嬌 vs 真的生氣）全部消失了。GPT-4 只看到文字，無法判斷說話者的真實情緒。GPT-4o 直接處理 audio token，保留了音高（pitch）、節奏（rhythm）、能量（energy）等 paralinguistic 特徵，所以能區分「開玩笑的生氣」跟「真的在生氣」。

### 開源復現：Mini-Omni / Qwen2-Audio

開源社群正在追：
- Mini-Omni 用 Whisper encoder + LLM + delay parallel decoding
- Qwen2-Audio 直接把 audio token interleave 進 LLM
- 還在快速演進中

---

## 12. Google Chirp 3

Google 的路線跟 OpenAI、Meta 不太一樣，他們押注 **Universal Speech Model (USM)**。

- **2B 參數**（相對小）
- **Self-supervised pretrain**：千萬小時無標註音訊 + 280 億句文字（100+ 語言）
- **小資料 fine-tune** 到具體語言/場景

#### Chirp 3 的特色

- 比前代更準、更快
- 內建 speaker diarization（誰在說話）
- 自動語言偵測（不用先指定語言）
- 內建去噪
- 不只 STT，**Chirp 3 HD voices** 還支援 31 種語言、248 種聲線的 TTS

#### 路線比較

```mermaid
graph TD
    subgraph "OpenAI 路線"
        OA1["大量弱監督資料<br/>(68 萬小時帶字幕音訊)"] --> OA2["訓出強大 ASR (Whisper)"]
        OA2 --> OA3["整合進 GPT-4o<br/>(端到端 audio-LLM)"]
    end
    
    subgraph "Meta 路線"
        M1["多語言多任務統一架構"] --> M2["SeamlessM4T"]
        M2 --> M3["一個模型 5 種任務<br/>100 種語言"]
    end
    
    subgraph "Google 路線"
        G1["千萬小時無標註音訊<br/>Self-supervised pretrain"] --> G2["USM / Chirp 3"]
        G2 --> G3["小資料 fine-tune<br/>到任何新語言/場景"]
    end
```

| 公司 | 核心模型 | 哲學 |
|---|---|---|
| OpenAI | Whisper + GPT-4o | 大規模弱監督；端到端 audio-LLM |
| Meta | SeamlessM4T | 統一架構，多任務多模態 |
| Google | Chirp 3 / USM | Self-supervised pretrain，小資料 fine-tune |

> **三條路線的取捨**：
> - **OpenAI** 靠海量有字幕的音訊（弱監督），優點是不用人工標註，缺點是字幕品質參差不齊（YouTube 自動字幕錯誤率 ~15%），模型需要大到能消化噪聲標籤。
> - **Meta** 想用一個模型解決所有語音任務，優點是部署簡單（一個模型打天下），缺點是每個單任務的效能可能不如專門模型。
> - **Google** 用 self-supervised learning（像語音版的 BERT），先在無標註音訊上學「語音的通用表示」，再用少量標註資料 fine-tune。優點是對低資源語言特別友善（只需幾小時的標註資料就能適配新語言），缺點是需要額外的 fine-tune 步驟。

---

## 13. Scaling Law — 為什麼變大就會變聰明

### Kaplan 2020 的發現

OpenAI 訓了一堆大小不同的 GPT，發現 test loss 跟以下三個量的對數，是一條漂亮的直線：

$$L(N, D, C) = a\, N^{-\alpha} + b\, D^{-\beta} + L_\infty$$

- $N$：參數量
- $D$：訓練資料量
- $C$：計算量

```mermaid
graph LR
    subgraph "Scaling Law 核心變數"
        N["N (Parameters)<br/>模型大小<br/>e.g. 125M → 175B"] 
        D["D (Data)<br/>訓練資料量<br/>e.g. 300B tokens"]
        C["C (Compute)<br/>計算量 FLOPs<br/>C ≈ 6ND"]
    end
    N --> L["Test Loss ↓<br/>(Power law 下降)"]
    D --> L
    C --> L
```

**含義**：你不用做架構創新，只要把這三個變數同時加大，loss 就會繼續降。這個觀察直接點燃了 GPT-3、GPT-4 的軍備競賽。

> **Power Law 的具體數字**：Kaplan 的實驗顯示 $\alpha \approx 0.076$（對參數量）、$\beta \approx 0.095$（對資料量）。意思是參數量每增加 10×，loss 下降約 $10^{-0.076} \approx 0.84$，即降 16%。這個 power law 在從 768 參數到 1.5B 參數的範圍內，跨了 6 個數量級都成立，相當驚人。
>
> **C ≈ 6ND 的由來**：一個 N 參數的 Transformer 處理 D 個 token，forward pass 約 2ND FLOPs（每個參數對每個 token 做一次乘加），backward pass 約 4ND FLOPs，總共 ≈ 6ND。所以 GPT-3（175B params × 300B tokens）大約需要 3.14×10²³ FLOPs。

### Chinchilla 2022 的修正

DeepMind 重新做了 Kaplan 的實驗，發現 Kaplan 漏算了 embedding 參數，且小模型 hyperparam 沒調好，結果偏差。

正確的結論：
> **參數量和資料量應該等比例增加，每個參數約配 20 token。**

GPT-3（175B 參數、300B token）其實**訓練不足**！同樣算力下，70B 參數 + 1.4T token 的 Chinchilla 完勝 175B 的 GPT-3。

```mermaid
graph TD
    subgraph "Chinchilla Optimal vs 實際做法"
        A["固定計算預算 C"] --> B["Kaplan 建議<br/>偏大模型 + 少量資料<br/>GPT-3: 175B params, 300B tokens<br/>token/param = 1.7"]
        A --> C["Chinchilla 建議<br/>平衡模型大小和資料<br/>Chinchilla: 70B params, 1.4T tokens<br/>token/param = 20"]
        A --> D["Overtraining（Llama 路線）<br/>偏小模型 + 大量資料<br/>Llama 3-8B: 8B params, 15T tokens<br/>token/param = 1875"]
    end
    
    B --> E["訓練成本低<br/>但推理貴<br/>(大模型每次推理都要跑全部參數)"]
    C --> F["訓練/推理平衡<br/>學術最優"]
    D --> G["訓練成本高<br/>但推理便宜<br/>(小模型推理快、記憶體小)"]
```

> **為什麼工業界選擇 overtrain？**：假設你要部署一個聊天機器人，每天處理 1 億個 request。一個 70B 模型每次推理需要 ~140GB 顯存、~80ms latency。而一個 8B 模型只需 ~16GB 顯存、~15ms latency。即使 8B 要多花 10× 的訓練成本來達到同等品質，只要部署超過幾個月，推理省下的算力就遠超額外的訓練成本。這就是 Llama 3 overtrain 的商業邏輯。

### 後續演進：Overtraining

Llama 系列把 Chinchilla 推得更極端：
- Llama 3-8B 訓了 15T token（每參數 1875 token，遠超 Chinchilla 比 20）
- 為什麼？因為**推理省**。一個訓很飽的小模型，推理成本遠低於同效能的大模型

### 三個層級的 Scaling Law 直覺

```mermaid
graph TD
    subgraph "三種 Scaling 策略"
        PS["Pretrain Scaling<br/>(Kaplan / Chinchilla)"]
        IS["Inference Scaling<br/>(o1, DeepSeek-R1)"]
        DS["Data Scaling<br/>(Synthetic Data)"]
    end
    
    PS --> PS_D["訓練時投入更多算力<br/>→ 模型本身更聰明"]
    IS --> IS_D["推理時投入更多算力<br/>→ 用 CoT 思考更久得到更好答案<br/>每個問題多花 10× token"]
    DS --> DS_D["用高品質/合成資料<br/>→ 同樣模型大小學更多東西<br/>Phi-3: 3.8B 媲美 7B"]
```

| 層級 | 描述 |
|---|---|
| **Pretrain Scaling** | Kaplan / Chinchilla：算力 → loss |
| **Inference Scaling** | o1, R1：推理時用 CoT 換更高品質 |
| **Data Scaling** | 高質量資料的價值遠高於低質量（synthetic data 興起）|

> **Inference Scaling 具體例子**：OpenAI o1 在做數學題時，模型不是直接回答，而是先生成一長串「思考過程」（Chain of Thought），可能花 10,000+ token 來推理一道題目（普通模型只花 100 token 直接回答）。這等於在推理時多花了 100× 的計算量，但準確率從 GPT-4 的 52% 提升到 o1 的 83%（AIME 2024 數學競賽）。本質上：Pretrain Scaling 讓模型「天生更聰明」，Inference Scaling 讓同一個模型「思考得更深」。
>
> **Data Scaling 的範例**：Microsoft 的 Phi-3-mini（3.8B 參數）在很多 benchmark 上打贏 Llama 3-8B，關鍵不是模型大，而是訓練資料品質高——大量使用 GPT-4 生成的教科書級 synthetic data + 精心過濾的網頁資料。同樣的模型大小，高品質資料讓 scaling curve 整體往下平移。

### 為什麼 Scaling Law 是「魔法」

它告訴我們：
> **智慧可能不是某個聰明的架構技巧，而是「足夠大、足夠多樣的計算」必然湧現的東西。**

這是為什麼 Transformer 看起來這麼簡單，卻能 scale 到 GPT-4 等級。也是為什麼大家追 DiT、追 Mamba 時，最在意的不是「在小模型上跑贏」，而是「scaling 曲線是不是漂亮」。

---

## 14. Multimodality — 把眼睛、耳朵掛到大腦上

### 三代多模態的演進

```mermaid
graph TD
    subgraph "第一代：Cascade（接龍）"
        direction LR
        A1["Image"] --> A2["CLIP"]
        A2 --> A3["描述文字"]
        A3 --> A4["GPT-4"]
        A4 --> A5["回答"]
    end
    
    subgraph "第二代：Bolted-on（外掛編碼器）"
        direction LR
        B1["Image"] --> B2["ViT"]
        B2 --> B3["MLP Projector"]
        B3 --> B4["Image tokens<br/>混進 LLM context"]
        B4 --> B5["LLM 回答"]
    end
    
    subgraph "第三代：Native Multimodal（原生）"
        direction LR
        C1["Text/Image/Audio<br/>全部 tokenize"] --> C2["統一 Transformer<br/>混合訓練"]
        C2 --> C3["任意模態輸出"]
    end
```

#### 第一代：Cascade（接龍）

簡單能用，但每一步都丟資訊，延遲高。

> **資訊損失的具體例子**：一張圖中有紅色和藍色的柱狀圖，CLIP 可能只描述「一張柱狀圖」而不提顏色對比的趨勢。每一步 cascade 都像有損壓縮，最終模型看到的已不是原始資料。

#### 第二代：Bolted-on（外掛編碼器）

LLaVA 路線。主流路線，效果不錯。但本質還是「LLM 為主、視覺為輔」。

#### 第三代：Native Multimodal（原生多模態）

GPT-4o, Gemini 路線：
- 從 pretrain 開始，所有模態都用 token 表示
- 用同一個 Transformer 處理 text / image / audio token
- 沒有外掛編碼器、沒有 projector

優點：模態之間真的能互動（例如「圖片裡這個聲音是什麼」）。
代價：訓練成本爆炸、需要大量混合模態資料。

### 把編碼器掛到 LLM 上的 5 種方法

| 方法 | 代表 | 結構 |
|---|---|---|
| MLP Projector | LLaVA | 視覺 token 直接接到 LLM 輸入 |
| Cross-Attn Resampler | Qwen-VL, BLIP-2 | 用 N 個 query 壓縮視覺資訊 |
| Perceiver Resampler | Flamingo | 多層 cross-attention |
| Gated Cross-Attn | Flamingo | 在 LLM layer 中插入視覺 cross-attn |
| Native Tokens | GPT-4o, Gemini | 視覺/音訊 → 離散 token，和文字混合 |

### 趨勢預測

未來 1–2 年：
- **任意模態 in、任意模態 out**（image in → audio out 之類）
- **Streaming multimodal**（一邊看你打字一邊聽你說話一邊回應）
- **World Model**（影片 + 文字 + 動作的統一表示，給機器人和遊戲用）

---

## 課程總結 — 你學到的「思想框架」

```mermaid
graph TD
    subgraph "架構積木庫"
        Diff["Diffusion<br/>(穩定訓練、多樣性)"]
        Trans["Transformer<br/>(Scaling、長序列)"]
        MoE2["MoE<br/>(稀疏激活、大容量)"]
        SSM2["SSM/Mamba<br/>(線性複雜度)"]
        RoPE2["RoPE<br/>(相對位置、外推)"]
        FA["FlashAttention<br/>(IO 優化)"]
    end
    
    subgraph "應用組合"
        DiT2["DiT = Diffusion + Transformer"]
        Sora2["Sora = DiT + 3D patches"]
        GPT4o["GPT-4o = Transformer + MoE + 多模態"]
        Llama["Llama 3 = Transformer + RoPE + Flash + GQA"]
        Jamba2["Jamba = Mamba + Transformer hybrid"]
    end
    
    Diff --> DiT2
    Trans --> DiT2
    DiT2 --> Sora2
    Trans --> GPT4o
    MoE2 --> GPT4o
    Trans --> Llama
    RoPE2 --> Llama
    FA --> Llama
    SSM2 --> Jamba2
    Trans --> Jamba2
```

### 五個你帶走的觀念

1. **任何任務都可以重寫成「序列預測」**
   Diffusion 預測噪聲序列、DETR 預測物體集合、SAM 預測 mask、Whisper 預測 token。Transformer 之所以橫掃一切，是因為它是最強的序列預測引擎。

2. **Scaling 是真正的 SOTA**
   架構創新只能領先 6 個月，把模型加大、資料加多、算力堆上去，效能還會繼續漲。設計新架構時，第一個要看的不是「small-scale benchmark 贏多少」，而是「scaling 曲線漂不漂亮」。

3. **模組化 = 可組合**
   現代 AI 模型是樂高。Encoder 一塊、Decoder 一塊、Projector 一塊，自由換。學會看出論文在拼哪些積木，比記住每篇論文重要得多。

4. **效率不是 nice-to-have，是 must-have**
   FlashAttention、MoE、Mamba、量化、speculative decoding。所有架構創新，最終都要面對「能不能在 GPU 上跑得動」這個問題。

5. **多模態是必然的方向**
   從 LLaVA → GPT-4o，從文字 → 圖像 → 影片 → 音訊。未來幾年的大事都會圍繞「如何把更多模態統一進同一個模型」。

### 接下來可以看的論文

如果這份教材讓你覺得「我想再深入」，建議按順序讀：

1. **DDPM**（Ho et al. 2020）
2. **DETR**（Carion et al. 2020）
3. **DiT**（Peebles & Xie 2022）
4. **SAM**（Kirillov et al. 2023）→ **SAM 2**（Ravi et al. 2024）
5. **LLaVA**（Liu et al. 2023）→ **Qwen2-VL**（Wang et al. 2024）
6. **Mixtral**（Jiang et al. 2024）
7. **Mamba**（Gu & Dao 2023）
8. **FlashAttention**（Dao et al. 2022）
9. **RoFormer / RoPE**（Su et al. 2021）
10. **Whisper**（Radford et al. 2022）
11. **Chinchilla**（Hoffmann et al. 2022）

### 最後一句話

> 把這些架構當成你工具箱裡的工具。
> 你不需要全部精通，但下次看到新論文時，
> 你能說出「啊，這就是 DiT + MoE + RoPE 的組合」。
> 那就夠了。

接下來，做你想做的東西吧。