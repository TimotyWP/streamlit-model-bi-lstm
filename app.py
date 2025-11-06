import streamlit as st
import tensorflow as tf
import numpy as np
import pickle
import re
from tensorflow.keras.preprocessing.sequence import pad_sequences

# ===========================================================================
# 1. PENGATURAN & PEMUATAN MODEL (DENGAN CACHE)
# ===========================================================================

# @st.cache_resource akan menyimpan model & tokenizer di memori
# Ini mencegah pemuatan ulang yang lambat setiap kali ada interaksi
@st.cache_resource
def load_artifacts():
    """
    Memuat semua file model, tokenizer, dan konfigurasi yang diperlukan.
    """
    try:
        # 1. Muat Konfigurasi
        with open('model_config.pickle', 'rb') as f:
            config = pickle.load(f)
        
        # 2. Muat Tokenizer
        with open('input_tokenizer.pickle', 'rb') as f:
            input_tokenizer = pickle.load(f)
        
        with open('desc_tokenizer.pickle', 'rb') as f:
            desc_tokenizer = pickle.load(f)
            
        # 3. Muat Model Inference (Encoder dan Decoder)
        # Kita perlu 'compile=False' karena kita hanya menggunakan untuk inference
        encoder_model = tf.keras.models.load_model('encoder_model.h5', compile=False)
        decoder_model = tf.keras.models.load_model('decoder_model.h5', compile=False)

        return config, input_tokenizer, desc_tokenizer, encoder_model, decoder_model

    except FileNotFoundError:
        st.error(
            "File model tidak ditemukan! Pastikan file berikut ada di folder yang sama:"
            "\n- encoder_model.h5"
            "\n- decoder_model.h5"
            "\n- input_tokenizer.pickle"
            "\n- desc_tokenizer.pickle"
            "\n- model_config.pickle"
        )
        return None
    except Exception as e:
        st.error(f"Terjadi kesalahan saat memuat model: {e}")
        return None

# ===========================================================================
# 2. FUNGSI HELPER (DARI NOTEBOOK ANDA)
# ===========================================================================

def clean_text(text):
    """Clean and normalize text"""
    if not isinstance(text, str):
        return str(text)
    
    # Convert to lowercase
    text = text.lower()
    # Remove URLs
    text = re.sub(r'http\S+|www\S+|https\S+', '', text)
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text)
    # Strip whitespace
    text = text.strip()
    return text

def decode_from_states_attention(states_value, encoder_outputs_value, desc_tokenizer, max_desc_len, decoder_model):
    """
    (Fungsi dari Step 8)
    Menghasilkan deskripsi dari status encoder dan output.
    """
    # Generate empty target sequence of length 1
    target_seq = np.zeros((1, 1))
    target_seq[0, 0] = desc_tokenizer.word_index.get('<start>', 1)

    # Sampling loop for generating sequences
    stop_condition = False
    decoded_sentence = []
    
    # Buat reverse-lookup (index -> word)
    reverse_word_index = {idx: word for word, idx in desc_tokenizer.word_index.items()}

    while not stop_condition:
        # Panggil decoder_model
        output_tokens, h, c = decoder_model.predict(
            [target_seq, encoder_outputs_value] + states_value,
            verbose=0
        )

        # Sample a token
        sampled_token_index = np.argmax(output_tokens[0, -1, :])
        sampled_word = reverse_word_index.get(sampled_token_index, '<OOV>')

        # Exit condition
        if sampled_word == '<end>' or len(decoded_sentence) > max_desc_len:
            stop_condition = True
        else:
            decoded_sentence.append(sampled_word)

        # Update the target sequence (token berikutnya)
        target_seq = np.zeros((1, 1))
        target_seq[0, 0] = sampled_token_index

        # Update states
        states_value = [h, c]

    return ' '.join(decoded_sentence)

def generate_description_manual(kategori, judul, ukuran, warna, bahan, artifacts):
    """
    (Fungsi dari Step 14)
    Menggabungkan semua langkah untuk menghasilkan deskripsi.
    """
    if artifacts is None:
        return "Gagal memuat artefak model. Tidak dapat membuat prediksi."

    # 1. Ekstrak artefak
    config, input_tokenizer, desc_tokenizer, encoder_model, decoder_model = artifacts
    max_input_len = config['max_input_len']
    max_desc_len = config['max_desc_len']

    # 2. Bersihkan input
    kategori = clean_text(kategori)
    judul = clean_text(judul)
    ukuran = clean_text(ukuran)
    warna = clean_text(warna)
    bahan = clean_text(bahan)

    # 3. Buat fitur input
    input_text = (
        f'<kategori> {kategori} '
        f'<judul> {judul} '
        f'<ukuran> {ukuran} '
        f'<warna> {warna} '
        f'<bahan> {bahan}'
    )

    # 4. Tokenize dan pad
    input_seq = input_tokenizer.texts_to_sequences([input_text])
    input_padded = pad_sequences(input_seq, maxlen=max_input_len, padding='post')

    # 5. Jalankan Encoder
    encoder_outputs_value, state_h, state_c = encoder_model.predict(input_padded, verbose=0)
    states_value = [state_h, state_c]

    # 6. Jalankan Decoder (Fungsi Attention)
    predicted_desc = decode_from_states_attention(
        states_value, 
        encoder_outputs_value, 
        desc_tokenizer, 
        max_desc_len, 
        decoder_model
    )
    
    return predicted_desc

# ===========================================================================
# 3. INTERFACE APLIKASI WEB STREAMLIT (VERSI DIPERBARUI)
# ===========================================================================

def main():
    st.set_page_config(page_title="Generator Deskripsi", layout="wide")
    st.title("🤖 Generator Deskripsi Produk Furnitur")
    st.write("Aplikasi ini menghasilkan deskripsi produk otomatis berdasarkan fitur-fitur yang Anda masukkan, menggunakan model Bi-LSTM dengan Attention.")

    # Muat semua artefak saat startup
    artifacts = load_artifacts()

    if artifacts:
        st.sidebar.header("Masukkan Fitur Produk")
        
        # Contoh input dari notebook untuk placeholder
        kategori_pl = "sofa"
        judul_pl = "Sofa L-Shape Modern Minimalis"
        warna_pl = "Abu-abu"
        bahan_pl = "Bahan: Fabric Premium | Rangka: Kayu Jati"

        # Buat form input di sidebar
        with st.sidebar.form(key='product_form'):
            kategori = st.text_input("Kategori", placeholder=kategori_pl)
            judul = st.text_input("Judul Produk", placeholder=judul_pl)
            
            # --- PERUBAHAN DI SINI ---
            st.sidebar.subheader("Dimensi Produk") # Judul kecil
            
            # Buat 3 kolom
            col1, col2, col3 = st.sidebar.columns(3)
            with col1:
                panjang = st.number_input("Panjang (cm)", min_value=0, value=250, step=1)
            with col2:
                lebar = st.number_input("Lebar (cm)", min_value=0, value=180, step=1)
            with col3:
                tinggi = st.number_input("Tinggi (cm)", min_value=0, value=85, step=1)
            
            st.sidebar.divider() # Pemisah
            # --- AKHIR PERUBAHAN ---

            warna = st.text_input("Warna", placeholder=warna_pl)
            bahan = st.text_area("Bahan", placeholder=bahan_pl)
            
            submit_button = st.form_submit_button(label='Buat Deskripsi')

        # Logika ketika tombol di-klik
        if submit_button:
            
            # --- PERUBAHAN DI SINI ---
            # Gabungkan kembali input dimensi menjadi satu string
            # yang diharapkan oleh model Anda
            ukuran_string = f"Panjang: {panjang} cm | Lebar: {lebar} cm | Tinggi: {tinggi} cm"
            # --- AKHIR PERUBAHAN ---

            # Periksa apakah input teks utama diisi
            if not all([kategori, judul, warna, bahan]):
                st.warning("Harap isi semua kolom teks (Kategori, Judul, Warna, Bahan).")
            else:
                with st.spinner("Model sedang membuat deskripsi..."):
                    # Panggil fungsi generator dengan string 'ukuran' yang baru
                    generated_desc = generate_description_manual(
                        kategori, judul, ukuran_string, warna, bahan, artifacts
                    )
                
                st.subheader("🎉 Hasil Deskripsi:")
                # --- GANTI DENGAN KODE BARU INI ---

                # 1. Perbaiki repetisi di akhir
                #    Pisahkan kalimatnya, cari kata yang berulang di akhir
                words = generated_desc.split()
                if len(words) > 10: # Pastikan tidak kosong
                    last_word = words[-1]
                    # Hapus semua kata terakhir jika mereka sama
                    while len(words) > 1 and words[-2] == last_word:
                        words.pop()
                    generated_desc = ' '.join(words)

                # 2. Hapus kata "end" jika masih ada
                generated_desc = generated_desc.replace(" end ", " ").replace(" end", "")

                # 3. (Opsional) Paksa penggantian detail
                #    Ini sedikit "curang" tapi menjamin akurasi
                #    generated_desc = re.sub(r'warna \w+', f'warna {warna}', generated_desc, 1)
                #    generated_desc = re.sub(r'bahan \w+', f'bahan {bahan}', generated_desc, 1)

                st.info(generated_desc)
                
                st.subheader("Data Input Anda:")
                # Tampilkan data terstruktur yang baru
                st.json({
                    "Kategori": kategori,
                    "Judul": judul,
                    "Dimensi": {
                         "Panjang": f"{panjang} cm",
                         "Lebar": f"{lebar} cm",
                         "Tinggi": f"{tinggi} cm"
                    },
                    "Ukuran (String dikirim ke model)": ukuran_string,
                    "Warna": warna,
                    "Bahan": bahan
                })

# Menjalankan aplikasi
if __name__ == "__main__":
    main()