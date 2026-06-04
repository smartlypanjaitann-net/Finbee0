import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

from sqlalchemy import create_engine, text
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.pipeline import Pipeline
from google import genai


# ======================================================
# KONFIGURASI AWAL
# ======================================================

st.set_page_config(
    page_title="FinBee - Smart Finance Busy Bee",
    page_icon="🐝",
    layout="wide"
)

st.title("🐝 FinBee - Smart Finance Busy Bee")
st.caption("Aplikasi pengelolaan keuangan pribadi berbasis data dan Generative AI")


# ======================================================
# KONEKSI DATABASE
# ======================================================

@st.cache_resource
def get_engine():
    db_url = st.secrets["database"]["url"]
    engine = create_engine(db_url)
    return engine


engine = get_engine()


# ======================================================
# LOAD DATA
# ======================================================

@st.cache_data(ttl=60)
def load_users():
    query = """
        SELECT 
            user_id, 
            nama, 
            umur, 
            pekerjaan
        FROM users
        ORDER BY user_id;
    """

    return pd.read_sql(query, engine)


@st.cache_data(ttl=60)
def load_categories():
    query = """
        SELECT 
            category_id, 
            category_name
        FROM categories
        ORDER BY category_name;
    """

    return pd.read_sql(query, engine)


@st.cache_data(ttl=60)
def load_transactions():
    query = """
        SELECT
            t.transaction_id,
            t.user_id,
            u.nama AS user_name,
            u.umur,
            u.pekerjaan,
            t.category_id,
            c.category_name,
            t.tanggal_input,
            t.tanggal_transaksi,
            t.tujuan_transaksi,
            t.keterangan,
            t.payment_method,
            t.amount
        FROM transactions t
        JOIN users u 
            ON t.user_id = u.user_id
        LEFT JOIN categories c 
            ON t.category_id = c.category_id
        ORDER BY t.tanggal_transaksi;
    """

    df = pd.read_sql(query, engine)

    if not df.empty:
        df["tanggal_input"] = pd.to_datetime(df["tanggal_input"])
        df["tanggal_transaksi"] = pd.to_datetime(df["tanggal_transaksi"])
        df["amount"] = pd.to_numeric(df["amount"], errors="coerce")

    return df


# ======================================================
# INSERT TRANSAKSI BARU
# ======================================================

def insert_transaction(
    user_id,
    category_id,
    tanggal_transaksi,
    tujuan_transaksi,
    keterangan,
    payment_method,
    amount
):
    query = text("""
        INSERT INTO transactions
            (
                user_id, 
                category_id, 
                tanggal_transaksi, 
                tujuan_transaksi, 
                keterangan, 
                payment_method, 
                amount
            )
        VALUES
            (
                :user_id, 
                :category_id, 
                :tanggal_transaksi, 
                :tujuan_transaksi, 
                :keterangan, 
                :payment_method, 
                :amount
            )
    """)

    with engine.begin() as conn:
        conn.execute(query, {
            "user_id": user_id,
            "category_id": category_id,
            "tanggal_transaksi": tanggal_transaksi,
            "tujuan_transaksi": tujuan_transaksi,
            "keterangan": keterangan,
            "payment_method": payment_method,
            "amount": amount
        })

# ======================================================
# MODEL KLASIFIKASI KATEGORI OTOMATIS
# ======================================================

def train_category_model(df):
    data = df.dropna(subset=["category_name"])

    if data.empty:
        return None

    data["text_input"] = (
        data["tujuan_transaksi"].fillna("").astype(str)
        + " "
        + data["keterangan"].fillna("").astype(str)
    )

    data = data[data["text_input"].str.strip() != ""]

    if len(data) < 10:
        return None

    X = data["text_input"]
    y = data["category_name"].astype(str)

    model = Pipeline([
        ("tfidf", TfidfVectorizer(lowercase=True)),
        ("clf", LogisticRegression(max_iter=1000))
    ])

    model.fit(X, y)
    return model


def predict_category(tujuan_transaksi, keterangan, model):
    if model is None:
        return "Data belum cukup untuk klasifikasi otomatis"

    text_input = f"{tujuan_transaksi} {keterangan}"
    prediction = model.predict([text_input])[0]

    return prediction


# ======================================================
# PREDIKSI PENGELUARAN BULAN DEPAN
# ======================================================

def predict_next_month_expense(user_df):
    if user_df.empty:
        return 0, pd.DataFrame()

    monthly = (
        user_df
        .set_index("tanggal_transaksi")
        .resample("M")["amount"]
        .sum()
        .reset_index()
    )

    monthly["month_index"] = np.arange(len(monthly))

    if len(monthly) < 3:
        prediction = monthly["amount"].mean()
        return round(float(prediction), 2), monthly

    X = monthly[["month_index"]]
    y = monthly["amount"]

    model = LinearRegression()
    model.fit(X, y)

    next_month_index = [[len(monthly)]]
    prediction = model.predict(next_month_index)[0]

    prediction = max(prediction, 0)

    return round(float(prediction), 2), monthly


# ======================================================
# REKOMENDASI FINANSIAL
# ======================================================

def generate_financial_recommendations(user_df):
    recommendations = []

    if user_df.empty:
        return [
            "Belum ada data transaksi. Tambahkan transaksi dulu sebelum meminta rekomendasi finansial."
        ]

    total_expense = user_df["amount"].sum()
    avg_expense = user_df["amount"].mean()

    category_spending = (
        user_df.groupby("category_name")["amount"]
        .sum()
        .sort_values(ascending=False)
    )

    top_category = category_spending.index[0]
    top_amount = category_spending.iloc[0]

    recommendations.append(
        f"Total pengeluaran kamu sebesar Rp {total_expense:,.0f}."
    )

    recommendations.append(
        f"Rata-rata nilai transaksi kamu adalah Rp {avg_expense:,.0f}."
    )

    recommendations.append(
        f"Kategori pengeluaran terbesar adalah {top_category} sebesar Rp {top_amount:,.0f}."
    )

    recommendations.append(
        f"Fokus penghematan pertama sebaiknya dimulai dari kategori {top_category}, karena kategori ini paling dominan."
    )

    if avg_expense > 100000:
        recommendations.append(
            "Rata-rata transaksi cukup besar. Coba cek transaksi bernilai tinggi dan pisahkan antara kebutuhan utama dan keinginan."
        )

    if len(category_spending) >= 3:
        recommendations.append(
            "Pengeluaran tersebar di beberapa kategori. Buat batas pengeluaran per kategori agar lebih mudah dikontrol."
        )

    return recommendations


# ======================================================
# CHATBOT GEMINI
# ======================================================

def ask_finbee_chatbot(question, user_summary):
    api_key = st.secrets["gemini"]["api_key"]
    client = genai.Client(api_key=api_key)

    prompt = f"""
Kamu adalah FinBee, asisten finansial pribadi berbasis data.

Tugas:
- Jawab pertanyaan user berdasarkan data keuangan yang diberikan.
- Gunakan bahasa Indonesia yang sederhana.
- Jangan mengarang angka di luar data.
- Jika data tidak cukup, katakan data belum cukup.
- Berikan saran yang praktis dan masuk akal.
- Jangan memberikan nasihat investasi berisiko tinggi.

Ringkasan data user:
{user_summary}

Pertanyaan user:
{question}
"""

    response = client.models.generate_content(
        model="gemini-2.0-flash",
        contents=prompt
    )

    return response.text


def build_user_summary(user_df, predicted_next_month):
    if user_df.empty:
        return "User belum memiliki transaksi."

    total_expense = user_df["amount"].sum()
    avg_expense = user_df["amount"].mean()

    category_summary = (
        user_df.groupby("category_name")["amount"]
        .sum()
        .sort_values(ascending=False)
        .reset_index()
    )

    category_text = "\n".join(
        [
            f"- {row['category_name']}: Rp {row['amount']:,.0f}"
            for _, row in category_summary.iterrows()
        ]
    )

    top_transactions = (
        user_df.sort_values("amount", ascending=False)
        .head(5)
    )

    top_transaction_text = "\n".join(
        [
            f"- {row['tanggal_transaksi'].date()} | {row['tujuan_transaksi']} | Rp {row['amount']:,.0f}"
            for _, row in top_transactions.iterrows()
        ]
    )

    summary = f"""
Total pengeluaran pada periode terpilih: Rp {total_expense:,.0f}
Rata-rata transaksi: Rp {avg_expense:,.0f}

Pengeluaran berdasarkan kategori:
{category_text}

Top 5 transaksi terbesar:
{top_transaction_text}

Prediksi pengeluaran bulan depan:
Rp {predicted_next_month:,.0f}
"""

    return summary


# ======================================================
# SIDEBAR
# ======================================================

users_df = load_users()
categories_df = load_categories()
transactions_df = load_transactions()

if users_df.empty:
    st.error("Data user masih kosong. Isi tabel users terlebih dahulu.")
    st.stop()

selected_user_name = st.sidebar.selectbox(
    "Pilih User",
    users_df["nama"].tolist()
)

selected_user = users_df[users_df["nama"] == selected_user_name].iloc[0]
selected_user_id = int(selected_user["user_id"])
selected_user_age = int(selected_user["umur"])
selected_user_job = selected_user["pekerjaan"]


user_transactions = transactions_df[
    transactions_df["user_id"] == selected_user_id
].copy()

page = st.sidebar.radio(
    "Menu",
    [
        "Dashboard",
        "Tambah Transaksi",
        "Klasifikasi Otomatis",
        "Prediksi Pengeluaran",
        "Rekomendasi Finansial",
        "Chatbot FinBee"
    ]
)


# ======================================================
# PAGE: DASHBOARD
# ======================================================

if page == "Dashboard":
    st.header("Dashboard Keuangan")

    col1, col2, col3 = st.columns(3)

    total_expense = user_transactions["amount"].sum() if not user_transactions.empty else 0
    transaction_count = len(user_transactions)
    avg_expense = user_transactions["amount"].mean() if not user_transactions.empty else 0

    col1.metric("Total Pengeluaran", f"Rp {total_expense:,.0f}")
    col2.metric("Jumlah Transaksi", f"{transaction_count}")
    col3.metric("Rata-rata Transaksi", f"Rp {avg_expense:,.0f}")

    st.write(f"User: {selected_user_name}")
    st.write(f"Umur: {selected_user_age}")
    st.write(f"Pekerjaan: {selected_user_job}")

    st.subheader("Data Transaksi")

    if user_transactions.empty:
        st.info("Belum ada transaksi.")
    else:
        st.dataframe(user_transactions, use_container_width=True)

        st.subheader("Pengeluaran per Kategori")

        category_chart = (
            user_transactions.groupby("category_name")["amount"]
            .sum()
            .reset_index()
            .sort_values("amount", ascending=False)
        )

        fig = px.bar(
            category_chart,
            x="category_name",
            y="amount",
            title="Total Pengeluaran Berdasarkan Kategori",
            labels={
                "category_name": "Kategori",
                "amount": "Total Pengeluaran"
            }
        )

        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Tren Pengeluaran Harian")

        daily_chart = (
            user_transactions.groupby("tanggal_transaksi")["amount"]
            .sum()
            .reset_index()
        )

        fig2 = px.line(
            daily_chart,
            x="tanggal_transaksi",
            y="amount",
            markers=True,
            title="Tren Pengeluaran Harian",
            labels={
                "tanggal_transaksi": "Tanggal",
                "amount": "Pengeluaran"
            }
        )

        st.plotly_chart(fig2, use_container_width=True)


# ======================================================
# PAGE: TAMBAH TRANSAKSI
# ======================================================

elif page == "Tambah Transaksi":
    st.header("Tambah Transaksi Baru")

    with st.form("form_add_transaction"):
        tanggal_transaksi = st.date_input("Tanggal Transaksi")

        tujuan_transaksi = st.text_input(
            "Tujuan Transaksi",
            placeholder="Contoh: makan siang, transportasi kampus, bayar kos"
        )

        keterangan = st.text_area(
            "Keterangan",
            placeholder="Contoh: beli nasi ayam di kantin"
        )

        amount = st.number_input(
            "Jumlah Pengeluaran",
            min_value=0.0,
            step=1000.0
        )

        payment_method = st.selectbox(
            "Metode Pembayaran",
            ["Cash", "Debit", "Credit Card", "E-Wallet", "Bank Transfer"]
        )

        selected_category = st.selectbox(
            "Kategori",
            categories_df["category_name"].tolist()
        )

        category_id = int(
            categories_df[
                categories_df["category_name"] == selected_category
            ]["category_id"].iloc[0]
        )

        submitted = st.form_submit_button("Simpan Transaksi")

        if submitted:
            insert_transaction(
                ser_id=selected_user_id,
                category_id=category_id,
                tanggal_transaksi=tanggal_transaksi,
                tujuan_transaksi=tujuan_transaksi,
                keterangan=keterangan,
                payment_method=payment_method,
                amount=amount
            )

            st.cache_data.clear()
            st.success("Transaksi berhasil disimpan.")
            st.rerun()


# ======================================================
# PAGE: KLASIFIKASI OTOMATIS
# ======================================================

elif page == "Klasifikasi Otomatis":
    st.header("Klasifikasi Kategori Otomatis")

    st.write(
        "Fitur ini menebak kategori transaksi berdasarkan tujuan transaksi dan keterangan."
    )

    model = train_category_model(transactions_df)

    tujuan_input = st.text_input(
        "Tujuan Transaksi",
        placeholder="Contoh: makan siang"
    )

    keterangan_input = st.text_area(
        "Keterangan",
        placeholder="Contoh: beli ayam geprek di kantin"
    )

    if st.button("Prediksi Kategori"):
        if tujuan_input.strip() == "" and keterangan_input.strip() == "":
            st.warning("Tujuan transaksi atau keterangan harus diisi.")
        else:
            predicted_category = predict_category(
                tujuan_input,
                keterangan_input,
                model
            )

            st.success(f"Prediksi kategori: {predicted_category}")


# ======================================================
# PAGE: PREDIKSI PENGELUARAN
# ======================================================

elif page == "Prediksi Pengeluaran":
    st.header("Prediksi Pengeluaran Bulan Depan")

    predicted_next_month, monthly_data = predict_next_month_expense(user_transactions)

    st.metric(
        "Prediksi Pengeluaran Bulan Depan",
        f"Rp {predicted_next_month:,.0f}"
    )

    if monthly_data.empty:
        st.info("Belum ada data untuk prediksi.")
    else:
        st.subheader("Data Pengeluaran Bulanan")

        fig = px.line(
            monthly_data,
            x="tanggal_transaksi",
            y="amount",
            markers=True,
            title="Tren Pengeluaran Bulanan",
            labels={
                "tanggal_transaksi": "Bulan",
                "amount": "Total Pengeluaran"
            }
        )

        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(monthly_data, use_container_width=True)


# ======================================================
# PAGE: REKOMENDASI FINANSIAL
# ======================================================

elif page == "Rekomendasi Finansial":
    st.header("Rekomendasi Finansial Berbasis Data")

    recommendations = generate_financial_recommendations(user_transactions)

    for i, rec in enumerate(recommendations, start=1):
        st.write(f"{i}. {rec}")
# ======================================================
# PAGE: CHATBOT FINBEE
# ======================================================

elif page == "Chatbot FinBee":
    st.header("Chatbot FinBee Berbasis Generative AI")

    predicted_next_month, _ = predict_next_month_expense(user_transactions)
    user_summary = build_user_summary(user_transactions, predicted_next_month)

    with st.expander("Lihat ringkasan data yang diberikan ke chatbot"):
        st.text(user_summary)

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    for chat in st.session_state.chat_history:
        with st.chat_message(chat["role"]):
            st.write(chat["content"])

    user_question = st.chat_input("Tanyakan kondisi keuanganmu ke FinBee...")

    if user_question:
        st.session_state.chat_history.append({
            "role": "user",
            "content": user_question
        })

        with st.chat_message("user"):
            st.write(user_question)

        with st.chat_message("assistant"):
            try:
                answer = ask_finbee_chatbot(user_question, user_summary)
                st.write(answer)
            except Exception as e:
                answer = f"Terjadi error saat memanggil Gemini API: {e}"
                st.error(answer)

        st.session_state.chat_history.append({
            "role": "assistant",
            "content": answer
        })