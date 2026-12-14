import streamlit as st
import pandas as pd                                                                                                                                                                                                                   
import joblib                                                                                                                                                                                                                         

# 1. Muat model yang sudah disimpan dari Colab                                                                                                                                                                                        
paket = joblib.load('model_attrition.pkl')                                                                                                                                                                                            
preprocessor = paket['preprocessor']                                                                                                                                                                                                  
defaults = paket['defaults']                                                                                                                                                                                                          
columns = paket['columns']                                                                                                                                                                                                            
                                                                                                                                                                                                                                        
st.set_page_config(page_title="Prediksi Employee Attrition", page_icon="👔", layout="centered")                                                                                                                                       
st.title("👔 Sistem Prediksi Karyawan Resign (Employee Attrition)")                                                                                                                                                                   
st.write("Aplikasi *Early Warning System* HR berbasis Random Forest (CRISP-DM).")                                                                                                                                                     
                                                                                                                                                                                                                                        
# Pilih skenario model di sidebar                                                                                                                                                                                                     
pilihan_model = st.sidebar.radio(                                                                                                                                                                                                     
    "Pilih Skenario Model:",                                                                                                                                                                                                          
    ("Class Weight (Paling Stabil - F1 Tertinggi)", "SMOTE (Akurasi Tertinggi 85.03%)")                                                                                                                                               
)                                                                                                                                                                                                                                     
if "Class Weight" in pilihan_model:
    model = paket['model_cw']
    st.sidebar.info(
        "**Performa Data Uji (Class Weight):**\n"
        "- Akurasi: **84.01%**\n"
        "- F1 Resign: **0.3733** *(tertinggi)*\n"
        "- Recall Resign: **29.79%**\n"
        "- GAP F1 Overfitting: **0.0792** *(paling stabil)*"
    )
else:
    model = paket['model_smote']
    st.sidebar.info(
        "**Performa Data Uji (SMOTE):**\n"
        "- Akurasi: **85.03%** *(+1.07% vs artikel)*\n"
        "- F1 Resign: **0.3333**\n"
        "- Recall Resign: **23.40%**\n"
        "- GAP F1 Overfitting: **0.5849**"
    )
                                                                                                                                                                                                                                        
st.subheader("Masukkan Data Karyawan")                                                                                                                                                                                                
col1, col2 = st.columns(2)

with col1:
    age = st.slider("Usia (Age)", 18, 60, 30)
    gaji_rupiah = st.number_input(
        "Gaji Bulanan (Rp)",
        min_value=3_000_000,
        max_value=50_000_000,
        value=10_000_000,
        step=500_000,
    )
    monthly_income = gaji_rupiah / 2_500  # Penyetaraan skala gaji Indonesia ke skala dataset IBM AS
    st.caption(f"Penyetaraan skala model IBM: ≈ ${monthly_income:,.0f} USD")
    years_at_company = st.slider("Lama Bekerja (Tahun)", 0, 40, 3)                                                                                                                                                                    
    distance = st.slider("Jarak Rumah ke Kantor (km)", 1, 30, 10)                                                                                                                                                                     
                                                                                                                                                                                                                                        
with col2:
    overtime = st.selectbox("Sering Lembur (OverTime)?", ["No", "Yes"])
    job_satisfaction = st.selectbox("Kepuasan Kerja (1=Rendah, 4=Sangat Puas)", [1, 2, 3, 4], index=2)
    marital_status = st.selectbox("Status Pernikahan", ["Single", "Married", "Divorced"])
    department = st.selectbox("Departemen", ["Research & Development", "Sales", "Human Resources"])

# Tombol Prediksi
if st.button("🔍 Prediksi Risiko Resign", type="primary"):                                                                                                                                                                            
    # Mulai dari nilai default agar semua 30 kolom lengkap
    input_data = defaults.copy()
    input_data['Age'] = age
    input_data['MonthlyIncome'] = monthly_income
    input_data['YearsAtCompany'] = years_at_company
    input_data['DistanceFromHome'] = distance
    input_data['OverTime'] = overtime                                                                                                                                                                                                 
    input_data['JobSatisfaction'] = job_satisfaction                                                                                                                                                                                  
    input_data['MaritalStatus'] = marital_status
    input_data['Department'] = department

    # Ubah ke DataFrame sesuai urutan kolom asli, lalu preprocess
    df_input = pd.DataFrame([input_data])[columns]
    X_input_clean = preprocessor.transform(df_input)

    # Prediksi kelas & probabilitas
    prediksi = model.predict(X_input_clean)[0]
    prob = model.predict_proba(X_input_clean)[0]

    st.divider()
    if prediksi == 1:
        st.error(f"⚠️ **BERISIKO RESIGN (Attrition = Yes)** — Probabilitas Resign: **{prob[1]*100:.1f}%**")                                                                                                                           
        st.info("Rekomendasi HR: Lakukan sesi konseling, evaluasi beban lembur, atau tinjau kompensasi karyawan ini.")                                                                                                                
    else:
        st.success(f"✅ **CENDERUNG BERTAHAN (Attrition = No)** — Probabilitas Bertahan: **{prob[0]*100:.1f}%**")

    # Grafik batang probabilitas
    prob_df = pd.DataFrame(
        {"Probabilitas (%)": [prob[0] * 100, prob[1] * 100]},
        index=["Bertahan (No)", "Resign (Yes)"],
    )
    st.subheader("Visualisasi Probabilitas Prediksi")
    st.bar_chart(prob_df)