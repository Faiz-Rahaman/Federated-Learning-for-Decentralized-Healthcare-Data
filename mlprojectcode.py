import numpy as np
import tensorflow as tf
import tensorflow_federated as tff

# Simulating decentralized healthcare data
NUM_CLIENTS = 5
NUM_SAMPLES = 100

# Generate synthetic patient data (structured data for diagnosis prediction)
def generate_client_data():
    x = np.random.rand(NUM_SAMPLES, 10)  # 10 health features (e.g., BP, sugar levels)
    y = np.random.randint(0, 2, NUM_SAMPLES)  # Binary labels (e.g., disease or no disease)
    return tf.data.Dataset.from_tensor_slices((x, y)).batch(10)

# Create multiple clients with their own local data
clients_data = [generate_client_data() for _ in range(NUM_CLIENTS)]

# Define a simple MLP model for healthcare predictions
def create_model():
    model = tf.keras.models.Sequential([
        tf.keras.layers.Dense(64, activation='relu', input_shape=(10,)),
        tf.keras.layers.Dense(32, activation='relu'),
        tf.keras.layers.Dense(1, activation='sigmoid')
    ])
    return model

# Convert Keras model to TFF for federated learning
def model_fn():
    keras_model = create_model()
    return tff.learning.from_keras_model(
        keras_model,
        input_spec=clients_data[0].element_spec,
        loss=tf.keras.losses.BinaryCrossentropy(),
        metrics=[tf.keras.metrics.Accuracy()]
    )

# Federated averaging process
iterative_process = tff.learning.algorithms.build_weighted_fed_avg(model_fn)

# Initialize the global model
state = iterative_process.initialize()

# Simulate federated training
for round_num in range(5):  # 5 training rounds
    client_data = [clients_data[i] for i in range(NUM_CLIENTS)]
    result = iterative_process.next(state, client_data)
    state = result.state
    print(f"Round {round_num + 1} completed")

# Save the final federated model
keras_model = create_model()
keras_model.set_weights(state.model.trainable)
keras_model.save("federated_healthcare_model.h5")
print("Federated model saved successfully!")