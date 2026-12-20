# Data Mining Subject Presentation & Viva Guide
**Project Title:** AI Based Plant Nutrients Deficiency Detection  
**Course:** Data Mining (BSCS Semester 5)  
**Institution:** Department of Computer Science, University of Narowal  
**Group Members:** 1. Zohaib • 2. Sehar • 3. Alisha  

---

## 1. How This Project Maps to the KDD (Knowledge Discovery in Databases) Pipeline

| KDD Stage | Implementation in Project | Key Outputs / Metrics |
| :--- | :--- | :--- |
| **1. Data Selection** | Multi-source crop foliar photography + negative Non-Plant images across 10 classes (`Nitrogen_N`, `Phosphorus_P`, `Potassium_K`, `Calcium_Ca`, `Magnesium_Mg`, `Sulphur_S`, `Iron_Fe`, `Zinc_Zn`, `Healthy`, `Irrelevant_Non_Plant`). | **3,884** real curated images (`2,739` train, `564` val, `581` test). |
| **2. Data Cleaning & Preprocessing** | Cryptographic **SHA-256 deduplication** across train/val/test splits (`scripts/audit_data_leakage_and_quality.py`), format verification (magic bytes), `0` missing values, and `StandardScaler` Z-score normalization. | **0% data leakage** between splits; **0** corrupted records. |
| **3. Feature Engineering & Transformation** | Converts unstructured leaf images into a **17-attribute structured tabular CSV** (`data/foliar_data_mining_dataset.csv`) using OpenCV & NumPy (`src/data_mining.py`). | RGB/HSV stats, **Excess Green Index**, **Chlorosis %**, **Necrosis %**, **Laplacian Sharpness**, **Sobel Edge Density**, **Intensity Entropy**. |
| **4. Data Mining (Supervised & Unsupervised)** | **Supervised:** Decision Tree (CART), Random Forest, KNN ($k=5$), SVM (RBF), Gaussian Naive Bayes, and MobileNetV2 Deep CNN.<br>**Unsupervised:** PCA, K-Means, Apriori-style Association Rules, Isolation Forest. | Evaluated identically on **581 held-out test records**. |
| **5. Pattern Evaluation & Knowledge Presentation** | Interactive 4-tab Streamlit dashboard with Confusion Matrices, Gini Feature Importance, extracted IF-THEN Decision Rules, Grad-CAM visual heatmaps, and English/Urdu prescriptions. | Real-time diagnostic & analytical presentation UI. |

---

## 2. Engineered Tabular Features (17 Attributes)

1. **Color Intensity Statistics:** `mean_r`, `mean_g`, `mean_b`, `std_r`, `std_g`, `std_b`
2. **Perceptual HSV Space:** `mean_hue`, `mean_saturation`, `mean_value`
3. **Botanical Spectral Ratios:**
   - `excess_green_index`: $\frac{2G - R - B}{R + G + B + \epsilon}$
   - `foliar_green_pct`, `chlorosis_yellow_pct`, `necrosis_brown_pct`
   - `green_yellow_ratio`
4. **Spatial Texture & Focus:**
   - `laplacian_sharpness` (blur/focus variance)
   - `sobel_edge_density` (interveinal & margin contrast)
   - `intensity_entropy` (Shannon entropy of pixel intensity distribution)

---

## 3. Verified Model Comparison (581 Held-Out Test Images)

| Algorithm | Category | Test Accuracy | Macro Precision | Macro Recall | Macro F1 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **MobileNetV2 (Deep CNN)** | Deep Learning | **70.22%** | **71.15%** | **71.08%** | **70.93%** |
| **Random Forest** | Ensemble (160 Trees) | **66.95%** | **66.81%** | **67.91%** | **67.01%** |
| **K-Nearest Neighbors ($k=5$)** | Instance-Based | 61.27% | 62.25% | 62.22% | 62.02% |
| **SVM (RBF Kernel)** | Kernel Method | 60.59% | 61.84% | 61.66% | 60.95% |
| **Decision Tree (CART)** | Tree-Based | 49.57% | 52.40% | 50.46% | 50.22% |
| **Gaussian Naive Bayes** | Probabilistic | 47.33% | 50.36% | 48.67% | 46.44% |

---

## 4. Unsupervised Discovery Highlights

* **Top Predictive Features (Random Forest Gini Importance):**
  1. `intensity_entropy` ($0.0808$)
  2. `excess_green_index` ($0.0769$)
  3. `foliar_green_pct` ($0.0696$)
  4. `laplacian_sharpness` ($0.0690$)
  5. `green_yellow_ratio` ($0.0660$)
* **Unsupervised Anomaly Detection (Isolation Forest):**
  * **96.0%** of `Irrelevant_Non_Plant` outliers flagged automatically without label supervision.
  * **92.84%** of genuine botanical leaves accepted as normal inliers.
* **Sample Mined Association Rules (Apriori-Style):**
  * `{Chlorosis=High AND Entropy=High}` $\Rightarrow$ **Nitrogen (N)** (Support: `0.0543`, Confidence: `55.82%`, **Lift: `5.42`**)
  * `{Greenness=High AND EdgeTexture=High}` $\Rightarrow$ **Potassium (K)** (Support: `0.0242`, Confidence: `40.00%`, **Lift: `3.90`**)
  * `{Greenness=High AND Chlorosis=Low}` $\Rightarrow$ **Healthy** (Support: `0.0363`, Confidence: `38.42%`, **Lift: `3.73`**)

---

## 5. Likely Viva Questions & Crisp Answers

1. **Q: Why convert leaf images into a CSV (`foliar_data_mining_dataset.csv`) if you already have a CNN?**  
   *A: A CNN learns black-box pixel filters, whereas Data Mining focuses on interpretable structured attributes, feature selection (Gini Importance), symbolic IF-THEN rules (CART), association rules (Support/Confidence/Lift), clustering (K-Means/PCA), and comparing classical learners fairly against deep learning.*
2. **Q: Why did Random Forest (66.95%) outperform Decision Tree (49.57%) and Naive Bayes (47.33%)?**  
   *A: Naive Bayes assumes feature independence (violated because RGB/HSV/Greenness features are correlated), and a single Decision Tree overfits or makes coarse axis-aligned splits. Random Forest uses bootstrap aggregation (bagging) across 160 decorrelated trees to reduce variance significantly.*
3. **Q: Why is Lift > 1 important in your Association Rules?**  
   *A: Confidence alone can be high if a class is very common. Lift measures how many times more likely the nutrient deficiency occurs given the condition compared to random baseline expectation ($\text{Lift} = \frac{P(A \cap B)}{P(A)P(B)}$). A Lift of `5.42` for `{Chlorosis=High & Entropy=High} => Nitrogen` proves strong statistical association.*
4. **Q: How did you prevent data leakage?**  
   *A: We ran SHA-256 cryptographic hashing across `train`, `val`, and `test` folders to eliminate exact duplicate images across splits, ensuring 0% train/test leakage.*
