import tensorflow as tf
from tensorflow import keras # Use this for imports
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, BatchNormalization, MaxPool2D, Flatten, Dense, Dropout, ELU
from tensorflow.keras.preprocessing.image import ImageDataGenerator # <-- Import for loading images

# 1. DEFINE THE IMAGE SIZE
IMAGE_SIZE = [128, 128]

model = Sequential()

model.add(Conv2D(64, (3,3),strides = (1,1), input_shape = IMAGE_SIZE + [3],kernel_initializer='glorot_uniform'))
model.add(ELU()) # Can use ELU directly since it's imported
model.add(BatchNormalization())

model.add(Conv2D(64, (3,3),strides = (1,1),kernel_initializer='glorot_uniform'))
model.add(ELU())
model.add(BatchNormalization())

model.add(MaxPool2D(pool_size=(2, 2), strides= (2,2)))

model.add(Conv2D(128, (3,3),strides = (1,1),kernel_initializer='glorot_uniform'))
model.add(ELU())
model.add(BatchNormalization())

model.add(Conv2D(128, (3,3),strides = (1,1),kernel_initializer='glorot_uniform'))
model.add(ELU())
model.add(BatchNormalization())

model.add(MaxPool2D(pool_size=(2, 2), strides= (2,2)))

model.add(Conv2D(256, (3,3),strides = (1,1),kernel_initializer='glorot_uniform'))
model.add(ELU())
model.add(BatchNormalization())

model.add(Conv2D(256, (3,3),strides = (1,1),kernel_initializer='glorot_uniform'))
model.add(ELU())
model.add(BatchNormalization())

model.add(MaxPool2D(pool_size=(2, 2), strides= (2,2)))

model.add(Flatten())
model.add(Dense(2048))
model.add(ELU())
model.add(BatchNormalization())
model.add(Dropout(0.5))

model.add(Dense(7, activation='softmax'))

model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])

# Print the model summary
model.summary()


# -----------------------------------------------------------------------
#               ▼▼▼ 2. ADDED TRAINING CODE ▼▼▼
# -----------------------------------------------------------------------

print("\nSetting up data generators...")

# Set up the data generators to load your images
train_datagen = ImageDataGenerator(rescale=1./255, validation_split=0.2)

# ▼▼▼ IMPORTANT ▼▼▼
# MAKE SURE 'data_image' IS THE NAME OF YOUR IMAGE FOLDER
# If your folder is named 'img_data', change this line
train_path = 'data_image' 
# ▲▲▲ IMPORTANT ▲▲▲

# Set up the generator for training data
train_generator = train_datagen.flow_from_directory(
    train_path,
    target_size=IMAGE_SIZE,
    batch_size=32,
    class_mode='categorical',
    subset='training' # Use 80% of images for training
)

# Set up the generator for validation data
validation_generator = train_datagen.flow_from_directory(
    train_path, # Use the same directory
    target_size=IMAGE_SIZE,
    batch_size=32,
    class_mode='categorical',
    subset='validation' # Use 20% of images for validation
)

# 2. Train the model
print("\nStarting model training...")
# This will take a long time. Watch the "Epoch" output.
history = model.fit(
    train_generator,
    steps_per_epoch=train_generator.samples // 32,
    validation_data=validation_generator,
    validation_steps=validation_generator.samples // 32,
    epochs=50  
)

# -----------------------------------------------------------------------
#               ▼▼▼ 3. ADDED SAVE COMMAND ▼▼▼
# -----------------------------------------------------------------------

print("\nTraining finished. Saving model as 'model.h5'...")
model.save('model.h5')
print("Model saved successfully! You can now run app.py")