import streamlit as st
from ultralytics import YOLO
from PIL import Image
import io
import hashlib
import pandas as pd

# =========================
# 1. 系統設定
# =========================

st.set_page_config(
    page_title="工業零件智慧檢測",
    layout="wide"
)

st.title("工業零件智慧檢測系統")

CLASS_NAMES = [
    "black_gasket",
    "black_ring",
    "white_ring"
]

@st.cache_resource
def load_model():
    return YOLO("best.pt")

model = load_model()

# 初始化檢測歷史紀錄
if "inspection_history" not in st.session_state:
    st.session_state.inspection_history = []

# =========================
# 2. 左右版面
# =========================

left, right = st.columns([1.15, 0.85], gap="large")


# =========================
# 3. 左側：圖片上傳
# =========================

with left:

    st.subheader("圖片上傳")

    uploaded_file = st.file_uploader(
        "點擊選擇圖片，或拖曳圖片至此處",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=False,
        label_visibility="visible"
    )

    image = None

    if uploaded_file is not None:

        image = Image.open(
            io.BytesIO(uploaded_file.getvalue())
        ).convert("RGB")

        # 新圖片上傳時，清除舊的檢測結果
        image_id = hashlib.md5(
            uploaded_file.getvalue()
        ).hexdigest()

        if st.session_state.get("image_id") != image_id:
            st.session_state.image_id = image_id
            st.session_state.result = None

        st.image(
            image,
            use_container_width=True
        )

    else:
        st.info("請上傳一張待檢測圖片。")


# =========================
# 4. 左側：數量輸入
# =========================

with left:

    st.subheader("產品標準數量")

    with st.form("inspection_form"):

        c1, c2, c3 = st.columns(3)

        with c1:
            gasket = st.number_input(
                "Black gasket",
                min_value=0,
                value=0,
                step=1
            )

        with c2:
            black_ring = st.number_input(
                "Black ring",
                min_value=0,
                value=0,
                step=1
            )

        with c3:
            white_ring = st.number_input(
                "White ring",
                min_value=0,
                value=0,
                step=1
            )

        # 表單提交按鈕
        submitted = st.form_submit_button(
            "開始判斷",
            use_container_width=True,
            disabled=(image is None)
        )

    # 按下開始判斷後才執行以下程式
    if submitted:

        # YOLO 模型偵測
        result = model.predict(
            image,
            conf=0.25,
            verbose=False
        )[0]

        # 統計數量
        detected = dict.fromkeys(CLASS_NAMES, 0)
        unknown_count = 0

        for class_id in result.boxes.cls.tolist():

            name = result.names[int(class_id)]
            name = name.lower().replace(" ", "_")

            if name in detected:
                detected[name] += 1
            else:
                unknown_count += 1

        # 標準數量
        expected = {
            "black_gasket": gasket,
            "black_ring": black_ring,
            "white_ring": white_ring
        }

        # 自動判斷
        if unknown_count > 0 or any(
            expected[name] == 0 and detected[name] > 0
            for name in CLASS_NAMES
        ):
            status = "錯件"

        elif any(
            detected[name] > expected[name]
            for name in CLASS_NAMES
        ):
            status = "多件"

        elif any(
            detected[name] < expected[name]
            for name in CLASS_NAMES
        ):
            status = "缺件"

        else:
            status = "合格"

        # 儲存結果
        st.session_state.result = {
            "detected": detected,
            "status": status,
            "image": result.plot()
        }

        # 將本次檢測結果加入歷史紀錄
        st.session_state.inspection_history.append({
            "status": status
        })

# =========================
# 5. 右側：檢測結果
# =========================

with right:

    st.subheader("檢測結果")

    data = st.session_state.get("result")

    if data is not None:

        st.markdown("#### 模型偵測數量")

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Black gasket",
            data["detected"]["black_gasket"]
        )

        c2.metric(
            "Black ring",
            data["detected"]["black_ring"]
        )

        c3.metric(
            "White ring",
            data["detected"]["white_ring"]
        )

        st.divider()

        # 顯示最終結果
        if data["status"] == "合格":
            st.success("OK：產品合格")

        else:
            st.error(f"NG：{data['status']}")

        # 顯示偵測後圖片
        st.markdown("#### 模型偵測影像")

        st.image(
            data["image"],
            channels="BGR",
            use_container_width=True
        )

        # 統計結果
        st.divider()
        st.subheader("檢測結果統計")

        history = st.session_state.inspection_history

        # 統計總數
        total_count = len(history)

        # 統計各種結果數量
        pass_count = sum(
            item["status"] == "合格" for item in history
        )

        missing_count = sum(
            item["status"] == "缺件" for item in history
        )

        extra_count = sum(
            item["status"] == "多件" for item in history
        )

        wrong_count = sum(
            item["status"] == "錯件" for item in history
        )

        # 異常總數
        abnormal_count = missing_count + extra_count + wrong_count

        # 合格率
        pass_rate = (
            pass_count / total_count * 100
            if total_count > 0 else 0
        )

        # 顯示統計數據
        col1, col2 = st.columns(2)

        with col1:
            st.metric("檢測總數", total_count)
            st.metric("異常數量", abnormal_count)

        with col2:
            st.metric("合格數量", pass_count)
            st.metric("合格率", f"{pass_rate:.1f}%")

        # 各種異常類型統計
        st.markdown("#### 異常類型統計")

        import pandas as pd

        stats_df = pd.DataFrame({
            "異常類型": ["缺件", "多件", "錯件"],
            "數量": [
                missing_count,
                extra_count,
                wrong_count
            ]
        })

        st.dataframe(
            stats_df,
            use_container_width=True,
            hide_index=True
        )

        # 異常類型長條圖
        st.markdown("#### 異常數量分布")

        chart_df = stats_df.set_index("異常類型")

        st.bar_chart(chart_df)

    else:

        st.info("等待檢測...")

        st.caption(
            "上傳圖片並設定產品標準數量，"
            "按下開始判斷後即可查看結果。"
        )