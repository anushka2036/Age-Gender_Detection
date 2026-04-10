import streamlit as st
from PIL import Image
import numpy as np
import os
import requests
from bs4 import BeautifulSoup

# ✅ Use tensorflow.keras (NOT keras)
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.layers import DepthwiseConv2D



def set_bg():
    st.markdown(
        """
        <style>
        .stApp {
            background: linear-gradient(rgba(255,255,255,0.75), rgba(255,255,255,0.75)),
                        url("https://images.unsplash.com/photo-1610832958506-aa56368176cf");
            background-size: cover;
            background-position: center;
            background-repeat: no-repeat;
            background-attachment: fixed;
        }
        </style>
        """,
        unsafe_allow_html=True
    )



set_bg()



class CustomDepthwiseConv2D(DepthwiseConv2D):
    def __init__(self, **kwargs):
        kwargs.pop('groups', None)
        super().__init__(**kwargs)



@st.cache_resource
def load_my_model():
    return load_model(
        'FV.h5',
        custom_objects={'DepthwiseConv2D': CustomDepthwiseConv2D},
        compile=False
    )


model = load_my_model()



labels = {
    0: 'apple', 1: 'banana', 2: 'beetroot', 3: 'bell pepper', 4: 'cabbage',
    5: 'capsicum', 6: 'carrot', 7: 'cauliflower', 8: 'chilli pepper',
    9: 'corn', 10: 'cucumber', 11: 'eggplant', 12: 'garlic', 13: 'ginger',
    14: 'grapes', 15: 'jalepeno', 16: 'kiwi', 17: 'lemon', 18: 'lettuce',
    19: 'mango', 20: 'onion', 21: 'orange', 22: 'paprika', 23: 'pear',
    24: 'peas', 25: 'pineapple', 26: 'pomegranate', 27: 'potato',
    28: 'raddish', 29: 'soy beans', 30: 'spinach', 31: 'sweetcorn',
    32: 'sweetpotato', 33: 'tomato', 34: 'turnip', 35: 'watermelon'
}

fruits = ['Apple', 'Banana', 'Bell pepper', 'Chilli pepper', 'Grapes',
          'Jalepeno', 'Kiwi', 'Lemon', 'Mango', 'Orange',
          'Paprika', 'Pear', 'Pineapple', 'Pomegranate', 'Watermelon']

vegetables = ['Beetroot', 'Cabbage', 'Capsicum', 'Carrot', 'Cauliflower',
              'Corn', 'Cucumber', 'Eggplant', 'Ginger', 'Lettuce',
              'Onion', 'Peas', 'Potato', 'Raddish', 'Soy beans',
              'Spinach', 'Sweetcorn', 'Sweetpotato', 'Tomato', 'Turnip']


os.makedirs("upload_images", exist_ok=True)



def fetch_calories(prediction):
    try:
        url = f'https://www.google.com/search?q=calories in {prediction}'
        req = requests.get(url).text
        soup = BeautifulSoup(req, 'html.parser')
        calories = soup.find("div", class_="BNeawe iBp4i AP7Wnd")
        return calories.text if calories else "Not available"
    except Exception as e:
        st.error("Unable to fetch calories")
        print(e)
        return None



def processed_img(img_path):
    img = load_img(img_path, target_size=(224, 224))
    img = img_to_array(img)
    img = img / 255.0
    img = np.expand_dims(img, axis=0)

    prediction = model.predict(img)
    y_class = np.argmax(prediction, axis=1)[0]

    result = labels[y_class]
    return result.capitalize()



def run():
    st.title("Fruits - Vegetable Classification")

    img_file = st.file_uploader("Choose an Image", type=["jpg", "png", "jpeg"])

    if img_file is not None:
        img = Image.open(img_file).resize((250, 250))
        st.image(img)

        
        file_path = os.path.join("upload_images", img_file.name)
        with open(file_path, "wb") as f:
            f.write(img_file.getbuffer())

        
        result = processed_img(file_path)

        if result in vegetables:
            st.info('**Category: Vegetable 🥦**')
        else:
            st.info('**Category: Fruit 🍎**')

        st.success(f"**Predicted: {result}**")

       
        cal = fetch_calories(result)
        if cal:
            st.warning(f"**{cal} (per 100g)**")

run()