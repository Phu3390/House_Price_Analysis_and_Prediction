import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style("whitegrid")
st.set_page_config(page_title="House Price Dashboard", layout="wide")

@st.cache_data
def load_data():
    return pd.read_csv("data/VN_House_price_Clean2.csv")

df = load_data()

feature_description = {
    "Address": "Địa chỉ bất động sản",
    "Price": "Giá bất động sản (tỷ VNĐ)",
    "Area": "Diện tích sử dụng (m²)",
    "Frontage": "Chiều rộng mặt tiền (m)",
    "Access Road": "Độ rộng đường vào nhà (m)",
    "House direction": "Hướng nhà",
    "Balcony direction": "Hướng ban công",
    "Floors": "Số tầng",
    "Bedrooms": "Số phòng ngủ",
    "Bathrooms": "Số phòng tắm",
    "City": "Thành phố",
    "District": "Quận/Huyện"
}
feature = ["Address", "Price", "Area", "Frontage", "Access Road", "Floors", "Bedrooms", "Bathrooms", "City", "District"]

physical_features = ["Area", "Frontage", "Access Road", "Floors", "Bedrooms", "Bathrooms", "City","Legal status","Furniture state"]  




st.sidebar.markdown("""
<h2 style="text-align:center;">🏠 HOUSE PRICE DASHBOARD</h2>
<p style="text-align:center; font-size:14px;">
Phân tích & dự đoán giá bất động sản Việt Nam
</p>
<hr>
""", unsafe_allow_html=True)

menu = st.sidebar.radio(
    "📌 Chọn chức năng",
    [
        "📊 Tổng quan dữ liệu",
        "📈 Phân tích đơn biến",
        "📉 Phân tích đa biến",
        "🧩 Phân cụm KMeans",
        "🤖 Mô hình dự đoán"
    ],
    index=0
)

st.sidebar.markdown("---")
st.sidebar.caption("© 2025 • Data Science Project")



# ===================
# TỔNG QUAN
# ===================
if menu == "📊 Tổng quan dữ liệu":

    st.title("📊 Tổng quan Dataset giá nhà")

    st.subheader("📍 1. Các biến trong dữ liệu")
    
    feature_df = pd.DataFrame(
        feature_description.items(),
        columns=["Tên biến", "Mô tả"]
    )
    st.dataframe(feature_df, use_container_width=True)

    st.subheader("📍 2. Một phần dữ liệu mẫu")
    st.dataframe(df[feature].head())

    st.subheader("📍 3. Thống kê mô tả")
    st.write(df[feature].describe())

# ===================
# ĐƠN BIẾN (chỉ phân bố từng biến)
# ===================
elif menu == "📈 Phân tích đơn biến":
    
    column = st.selectbox("Chọn biến để xem phân bố:", physical_features)

    st.title(f"📈 Phân bố của biến {column}")

    if df[column].dtype in ["int64", "float64"]:
        fig, axes = plt.subplots(1, 2, figsize=(14,5))

        # Histogram
        sns.histplot(df[column], kde=True, ax=axes[0])
        axes[0].set_title(f"Histogram - {column}")
        axes[0].set_xlabel(column)
        axes[0].set_ylabel("Tần suất")

        # Boxplot
        sns.boxplot(x=df[column], ax=axes[1])
        axes[1].set_title(f"Boxplot - {column}")
        axes[1].set_xlabel(column)

        st.pyplot(fig)

    else:
        fig, ax = plt.subplots(figsize=(10,5))
        df[column].value_counts().plot(kind="bar", ax=ax)
        ax.set_title(f"Bar chart - {column}")
        ax.set_xlabel(column)
        ax.set_ylabel("Số lượng")
        st.pyplot(fig)


# ===================
# ĐA BIẾN
# ===================
elif menu == "📉 Phân tích đa biến":

    st.title("📉 Phân tích đa biến")

    physical_features_bin = ["Area_bin", "Frontage_bin", "Access_Road_bin", 
                                "Floors", "Bedrooms", "Bathrooms","Legal status",'Furniture state']
    physical_featuress = ["Area", "Frontage", "Access Road", "Floors", "Bedrooms", "Bathrooms"]

    # =========================
    # PHẦN 1: Price theo từng physical feature
    # =========================
    st.subheader("1. Giá trung bình theo đặc trưng vật lý")

    feature_sel = st.selectbox(
        "Chọn đặc trưng vật lý:",
        physical_features_bin,
        help="Chọn biến để xem giá trung bình"
    )

    # drop missing groups
    target_group = df.groupby(feature_sel)["Price"].mean().dropna()

    fig1, ax1 = plt.subplots(figsize=(10,5))
    ax1.bar(target_group.index.astype(str), target_group.values)
    ax1.set_title(f"Giá trung bình theo {feature_sel}")
    ax1.set_xlabel(feature_sel)
    ax1.set_ylabel("Giá trung bình (tỷ)")
    ax1.tick_params(axis="x", rotation=45)

    st.pyplot(fig1)
    
        # =========================
    # PHẦN 3: Boxplot Price theo City (Top 10)
    # =========================
    st.subheader("2. Boxplot phân bố giá theo Top 10 City")

    top10_city = df["City"].value_counts().head(10).index
    df_city_top = df[df["City"].isin(top10_city)]

    fig3, ax3 = plt.subplots(figsize=(12,6))
    sns.boxplot(data=df_city_top, x="City", y="Price", ax=ax3)

    ax3.set_title("Phân bố giá nhà theo Top 10 thành phố")
    ax3.set_xlabel("City")
    ax3.set_ylabel("Price (tỷ)")
    ax3.tick_params(axis="x", rotation=35)

    st.pyplot(fig3)



    # =========================
    # PHẦN 2: Clustered bar chart City vs Price theo feature
    # =========================
    st.subheader("3. So sánh City theo đặc trưng vật lý")

    feature_sel2 = st.selectbox(
        "Chọn biến làm legend:",
        physical_features_bin,
        help="Biến dùng để phân nhóm legend"
    )

    # lấy top 10 city
    top10_city = df["City"].value_counts().head(10).index
    df_city = df[df["City"].isin(top10_city)]

    # pivot table tạo grouped values
    pivot_df = df_city.pivot_table(
        index="City",
        columns=feature_sel2,
        values="Price",
        aggfunc="mean"
    )

    # vẽ clustered bar chart
    fig2, ax2 = plt.subplots(figsize=(12,6))
    pivot_df.plot(kind="bar", ax=ax2)

    ax2.set_title(f"Giá trung bình theo City & nhóm {feature_sel2}")
    ax2.set_xlabel("Thành phố")
    ax2.set_ylabel("Giá trung bình (tỷ)")
    ax2.tick_params(axis="x", rotation=35)
    ax2.legend(title=feature_sel2)

    st.pyplot(fig2)
    
    # =========================
    # PHẦN 3: Heatmap tương quan biến vật lý với Price
    # =========================
    st.subheader("4. Heatmap tương quan giữa các biến vật lý và Price")

    cols = physical_featuress + ["Price"]

    corr = df[cols].corr()

    fig3, ax3 = plt.subplots(figsize=(8,6))
    sns.heatmap(corr, annot=True, cmap="coolwarm")
    ax3.set_title("Heatmap tương quan giữa Price và các biến vật lý")

    st.pyplot(fig3)

elif menu == "🤖 Mô hình dự đoán":

    st.title("🤖 Mô hình dự đoán giá – XGBoost optimized")

    from xgboost import XGBRegressor
    from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

    st.subheader("📌 Load mô hình đã huấn luyện")

    try:
        model = XGBRegressor()
        model.load_model("xgboost_optimized1.json")

        st.success("✔ Load model thành công!")

        # ---------------------------------------
        # 1. DEFINE features
        # ---------------------------------------
        num_features = ['Area', 'Access Road', 'Floors', 'Bedrooms', 'Bathrooms', 'Frontage']
        cat_features = ['City', 'District', 'Legal status', 'Furniture state']

        feature_cols = num_features + cat_features
        target = "Price"

        X = df[feature_cols].copy()
        y = df[target]

        # ---------------------------------------
        # 2. Label Encode categorical variables
        # ---------------------------------------
        from sklearn.preprocessing import LabelEncoder, StandardScaler

        label_encoders = {}
        for col in cat_features:
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col])
            label_encoders[col] = le


        # ---------------------------------------
        # 3. Standardize numeric features
        # ---------------------------------------
        scaler = StandardScaler()
        X[num_features] = scaler.fit_transform(X[num_features])

        # ---------------------------------------
        # 4. Train/test split
        # ---------------------------------------
        from sklearn.model_selection import train_test_split

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        # ---------------------------------------
        # 5. Predict
        # ---------------------------------------
        y_pred = model.predict(X_test)

        # ---------------------------------------
        # 6. Evaluation metrics
        # ---------------------------------------
        r2 = r2_score(y_test, y_pred)
        rmse = mean_squared_error(y_test, y_pred) ** 0.5
        mae = mean_absolute_error(y_test, y_pred)

        st.subheader("📍 Kết quả đánh giá mô hình")

        st.write(f"✔ **R² score:**  {r2:.3f}")
        st.write(f"✔ **RMSE:**      {rmse:.3f}")
        st.write(f"✔ **MAE:**       {mae:.3f}")

        # ---------------------------------------
        # 7. Feature importance (sorted)
        # ---------------------------------------
        st.subheader("📊 Feature importance từ mô hình XGBoost")

        feature_importance = model.feature_importances_

        # tạo series để sort
        fi_series = pd.Series(feature_importance, index=feature_cols).sort_values(ascending=True)

        fig, ax = plt.subplots(figsize=(8,5))
        ax.barh(fi_series.index, fi_series.values)
        ax.set_title("Feature Importance (sorted)")
        st.pyplot(fig)


    except Exception as e:
        st.error("⚠ Mô hình không load được hoặc sai cấu hình!")
        st.text(str(e))

        # -----------------------------
    # 8. User prediction input form
    # -----------------------------
    st.subheader("🧮 Thử dự đoán giá với thông tin bạn nhập")

    with st.form("predict_form"):

        col1, col2 = st.columns(2)

        # SELECT categorical fields
        with col1:
            user_city = st.selectbox("City", sorted(df["City"].unique()))
            user_legal = st.selectbox("Legal status", sorted(df["Legal status"].unique()))
            user_furniture = st.selectbox("Furniture state", sorted(df["Furniture state"].unique()))

        with col2:
            user_district = st.selectbox("District", sorted(df["District"].unique()))

        col3, col4, col5 = st.columns(3)
        with col3:
            user_area = st.number_input("Area (m2)", min_value=5.0)

        with col4:
            user_frontage = st.number_input("Frontage (m)", min_value=1.0)

        with col5:
            user_access = st.number_input("Access Road (m)", min_value=1.0)

        col6, col7, col8 = st.columns(3)
        with col6:
            user_floors = st.number_input("Floors", min_value=1)

        with col7:
            user_bedrooms = st.number_input("Bedrooms", min_value=0)

        with col8:
            user_bathrooms = st.number_input("Bathrooms", min_value=0)

        submit = st.form_submit_button("Dự đoán giá nhà")
        
    # Build City -> District mapping
    city_to_districts = (
        df.groupby("City")["District"]
        .unique()
        .apply(lambda x: set(x))
        .to_dict()
    )

    # Build District -> City mapping
    district_to_city = (
        df.groupby("District")["City"]
        .unique()
        .apply(lambda x: x[0])
        .to_dict()
    )
    if submit:

        # ---- VALIDATE city-district ----
        if user_city not in df["City"].unique():
            st.error("❌ City bạn chọn không tồn tại trong dữ liệu!")
            st.stop()

        if user_district not in df["District"].unique():
            st.error("❌ District bạn chọn không tồn tại trong dữ liệu!")
            st.stop()

        # city và district phải match
        valid_districts = city_to_districts[user_city]
        if user_district not in valid_districts:
            st.error(f"❌ District '{user_district}' không thuộc City '{user_city}'!")
            st.stop()

        # district -> city phải match khi user thay đổi field
        mapped_city = district_to_city[user_district]
        if mapped_city != user_city:
            st.error(f"❌ District '{user_district}' thuộc City '{mapped_city}', không phải '{user_city}'!")
            st.stop()


        # ---- VALIDATE PHYSICAL VALUE ----
        physical_limits = {
            "Area": 20,
            "Access Road": df["Access Road"].min(),
            "Floors": df["Floors"].min(),
            "Bedrooms": df["Bedrooms"].min(),
            "Bathrooms": df["Bathrooms"].min(),
            "Frontage": df["Frontage"].min()
        }
        
        


        invalid_phys = []
        if user_area < physical_limits["Area"]:
            invalid_phys.append("Area")

        if user_access < physical_limits["Access Road"]:
            invalid_phys.append("Access Road")

        if user_floors < physical_limits["Floors"]:
            invalid_phys.append("Floors")

        if user_bedrooms < physical_limits["Bedrooms"]:
            invalid_phys.append("Bedrooms")

        if user_bathrooms < physical_limits["Bathrooms"]:
            invalid_phys.append("Bathrooms")

        if user_frontage < physical_limits["Frontage"]:
            invalid_phys.append("Frontage")

        if len(invalid_phys) > 0:
            st.error(
                f"❌ Các biến {invalid_phys} nhập nhỏ hơn giá trị nhỏ nhất trong dataset!"
            )
            st.stop()
        user_input = {
        "Area": user_area,
        "Access Road": user_access,
        "Floors": user_floors,
        "Bedrooms": user_bedrooms,
        "Bathrooms": user_bathrooms,
        "Frontage": user_frontage,
        "City": user_city,
        "District": user_district,
        "Legal status": user_legal,
        "Furniture state": user_furniture
    }
        input_df = pd.DataFrame([user_input])

        for col in cat_features:
            input_df[col] = label_encoders[col].transform(input_df[col])

        input_df[num_features] = scaler.transform(input_df[num_features])

        price_pred = model.predict(input_df)[0]

        st.success(f"💰 Giá dự đoán: **{price_pred:.3f} tỷ VNĐ**")
# ===================
# PHÂN CỤM K-MEANS (TỐI ƯU TỐC ĐỘ)
# ===================
elif menu == "🧩 Phân cụm KMeans":

    import matplotlib.pyplot as plt
    import seaborn as sns
    from sklearn.preprocessing import StandardScaler
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    from sklearn.decomposition import PCA

    st.title("🧩 Phân cụm KMeans – Inertia & Silhouette (tối ưu tốc độ)")


    # -----------------------------
    # 1. Chọn cột vật lý để phân cụm
    # -----------------------------
    physical_cols = [
        "Area", "Floors", "Bedrooms",
        "Bathrooms", "Frontage", "Access Road"
    ]

    X = df[physical_cols]

    # -----------------------------
    # 2. Chuẩn hóa dữ liệu
    # -----------------------------
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # -----------------------------
    # 3. Tính Inertia & Silhouette
    # -----------------------------
    st.subheader("📊 Đánh giá số cụm (k)")

    inertias = []
    sil_scores = []
    k_vals = list(range(2, 9))

    sample_size = min(3000, len(X_scaled))

    for k in k_vals:
        km = KMeans(
            n_clusters=k,
            random_state=42,
            n_init=10
        )
        labels = km.fit_predict(X_scaled)

        inertias.append(km.inertia_)

        sil = silhouette_score(
            X_scaled,
            labels,
            sample_size=sample_size,
            random_state=42
        )
        sil_scores.append(sil)

        # st.write(
        #     f"✔ k = {k} | Inertia = {km.inertia_:.2f} "
        #     f"| Silhouette ≈ {sil:.4f}"
        # )

    # -----------------------------
    # 4. Elbow plot
    # -----------------------------
    fig1, ax1 = plt.subplots(figsize=(7, 5))
    sns.lineplot(x=k_vals, y=inertias, marker="o", ax=ax1)
    ax1.set_title("Elbow Method – Inertia theo k")
    ax1.set_xlabel("Số cụm (k)")
    ax1.set_ylabel("Inertia")
    ax1.grid(alpha=0.3)
    st.pyplot(fig1)

    # -----------------------------
    # 5. Silhouette plot
    # -----------------------------
    fig2, ax2 = plt.subplots(figsize=(7, 5))
    sns.lineplot(x=k_vals, y=sil_scores, marker="o", ax=ax2)
    ax2.set_title("Silhouette Score theo k (sampling)")
    ax2.set_xlabel("Số cụm (k)")
    ax2.set_ylabel("Silhouette Score")
    ax2.grid(alpha=0.3)
    st.pyplot(fig2)

    # -----------------------------
    # 6. Chọn k & phân cụm cuối
    # -----------------------------
    st.subheader("🔧 Phân cụm với k được chọn")

    k = st.slider("Chọn số cụm (k)", 2, 10, value=3)

    final_km = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )
    df["Cluster"] = final_km.fit_predict(X_scaled)

    st.success(f"✔ Đã phân cụm dữ liệu thành {k} nhóm")

    # -----------------------------
    # 7. PCA visualization
    # -----------------------------
    st.subheader("🔍 Trực quan hóa cụm bằng PCA (2D)")

    pca = PCA(n_components=2)
    components = pca.fit_transform(X_scaled)

    fig3, ax3 = plt.subplots(figsize=(8, 6))
    scatter = ax3.scatter(
        components[:, 0],
        components[:, 1],
        c=df["Cluster"],
        cmap="viridis",
        alpha=0.7
    )
    ax3.set_xlabel("Principal Component 1")
    ax3.set_ylabel("Principal Component 2")
    ax3.set_title("KMeans Clusters visualized by PCA")
    st.pyplot(fig3)

    # -----------------------------
    # 8. Cluster profiling
    # -----------------------------
    st.subheader("📈 Giá trung bình theo từng cụm")

    cluster_summary = (
        df.groupby("Cluster")["Price"]
        .mean()
        .reset_index()
        .rename(columns={"Price": "Giá trung bình (tỷ)"})
    )
    
    profile_cols = [
        "Area",
        "Frontage",
        "Access Road",
        "Floors",
        "Bedrooms",
        "Bathrooms",
        "Price"
    ]

    cluster_profile = (
        df.groupby("Cluster")[profile_cols]
        .mean()
        .round(2)
        .reset_index()
    )

    st.dataframe(cluster_profile, use_container_width=True)

    fig4, ax4 = plt.subplots(figsize=(6, 4))
    ax4.bar(
        cluster_summary["Cluster"],
        cluster_summary["Giá trung bình (tỷ)"]
    )
    ax4.set_xlabel("Cluster")
    ax4.set_ylabel("Giá trung bình (tỷ)")
    ax4.set_title("So sánh giá trung bình giữa các cụm")
    st.pyplot(fig4)
