import json
from pathlib import Path
import numpy as np
import streamlit as st
import joblib
import tensorflow as tf
from PIL import Image
from skimage.feature import local_binary_pattern, hog
from skimage.color import rgb2gray, rgb2hsv
st.set_page_config(page_title='Somali Waste Classification',page_icon='♻️')
st.title('♻️ Somali Waste Classification')
st.write('Choose a project, upload a waste image, and view its predicted category.')
ROOT=Path(__file__).parent
projects=json.loads((ROOT/'projects.json').read_text(encoding='utf-8'))
@st.cache_resource
def load_assets(model_file,model_type,class_file):
    model=tf.keras.models.load_model(ROOT/model_file) if model_type=='cnn' else joblib.load(ROOT/model_file)
    classes=json.loads((ROOT/class_file).read_text(encoding='utf-8'))
    return model,classes
def make_engineered_features(image):
    a=np.asarray(image.convert('RGB').resize((128,128)),dtype=np.uint8)
    hsv=rgb2hsv(a/255.0)
    hist=np.concatenate([np.histogram(hsv[:,:,k],bins=16,range=(0,1),density=True)[0] for k in range(3)])
    moments=np.array([v for k in range(3) for v in (a[:,:,k].mean()/255,a[:,:,k].std()/255)])
    gray=rgb2gray(a/255.0)
    lbp=local_binary_pattern((gray*255).astype('uint8'),8,1,'uniform')
    lbp_hist=np.histogram(lbp,bins=np.arange(0,11),density=True)[0]
    hog_features=hog(gray,orientations=9,pixels_per_cell=(16,16),cells_per_block=(2,2),feature_vector=True)
    center=a[32:96,32:96].mean((0,1))
    border=np.concatenate([a[:32].reshape(-1,3),a[96:].reshape(-1,3),a[32:96,:32].reshape(-1,3),a[32:96,96:].reshape(-1,3)]).mean(0)
    domain=np.r_[center/255,border/255,np.abs(center-border)/255]
    return np.concatenate([hist,moments,lbp_hist,hog_features,domain]).reshape(1,-1).astype(np.float32)
project_name=st.selectbox('Choose project',list(projects.keys()))
config=projects[project_name]
model,classes=load_assets(config['model_file'],config['model_type'],config['class_file'])
uploaded=st.file_uploader('Upload waste image',type=['jpg','jpeg','png','webp'])
if uploaded:
    try:
        image=Image.open(uploaded).convert('RGB')
        st.image(image,caption='Uploaded image',use_container_width=True)
        if config['model_type']=='cnn':
            arr=np.asarray(image.resize((128,128)),dtype=np.float32)/255.0
            probabilities=model.predict(arr[None,...],verbose=0)[0]
        elif config['model_type']=='knn':
            arr=np.asarray(image.resize((32,32)),dtype=np.float32).reshape(1,-1)/255.0
            probabilities=model.predict_proba(arr)[0]
        else:
            probabilities=model.predict_proba(make_engineered_features(image))[0]
        idx=int(np.argmax(probabilities))
        st.success(f'Predicted class: {classes[idx]}')
        st.metric('Model confidence',f'{probabilities[idx]*100:.2f}%')
        st.subheader('Class probabilities')
        st.bar_chart({classes[i]:float(probabilities[i]) for i in range(len(classes))})
        st.caption(f"Selected model: {config.get('selected_model','configured model')}. Confidence is not a guarantee; review uncertain predictions manually.")
    except Exception as exc:
        st.error(f'Prediction failed: {exc}')
st.divider(); st.caption('SIMAD University | Master of Data Science')
