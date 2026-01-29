import tensorflow as tf
from tensorflow.keras import layers
import numpy as np
import matplotlib.pyplot as plt

# Parameters
latent_dim = 100
epochs = 500
batch_size = 32
sample_interval = 100


# Generate real 2D data (Gaussian)
def generate_real_data(samples):
    return np.random.normal(0, 1, (samples, 2))


# Build Generator
def build_generator():
    model = tf.keras.Sequential([
        layers.Dense(16, activation='relu', input_dim=latent_dim),
        layers.Dense(32, activation='relu'),
        layers.Dense(2, activation='linear')  # Output 2D points
    ])
    return model


# Build Discriminator
def build_discriminator():
    model = tf.keras.Sequential([
        layers.Dense(32, activation='relu', input_dim=2),
        layers.Dense(16, activation='relu'),
        layers.Dense(1, activation='sigmoid')  # Output probability
    ])
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model


# Build GAN (generator + frozen discriminator)
def build_gan(generator, discriminator):
    discriminator.trainable = False
    model = tf.keras.Sequential([generator, discriminator])
    model.compile(optimizer='adam', loss='binary_crossentropy')
    return model


# Plot generated samples
def plot_generated_samples(epoch, generator):
    noise = np.random.normal(0, 1, (100, latent_dim))
    generated_samples = generator.predict(noise)
    plt.scatter(generated_samples[:, 0], generated_samples[:, 1], c='blue', label='Generated')
    real_samples = generate_real_data(100)
    plt.scatter(real_samples[:, 0], real_samples[:, 1], c='red', label='Real')
    plt.legend()
    plt.title(f"Generated Samples at Epoch {epoch}")
    plt.show()


# Initialize networks
generator = build_generator()
discriminator = build_discriminator()
gan = build_gan(generator, discriminator)


# Train GAN
def train_gan(epochs, batch_size, sample_interval):
    for epoch in range(epochs):
        # Train Discriminator
        real_samples = generate_real_data(batch_size)
        fake_samples = generator.predict(np.random.normal(0, 1, (batch_size, latent_dim)))

        real_labels = np.ones((batch_size, 1))
        fake_labels = np.zeros((batch_size, 1))

        d_loss_real = discriminator.train_on_batch(real_samples, real_labels)
        d_loss_fake = discriminator.train_on_batch(fake_samples, fake_labels)
        d_loss = 0.5 * np.add(d_loss_real, d_loss_fake)

        # Train Generator
        noise = np.random.normal(0, 1, (batch_size, latent_dim))
        valid_labels = np.ones((batch_size, 1))  # Generator tries to fool discriminator
        g_loss = gan.train_on_batch(noise, valid_labels)

        # Print progress
        if epoch % sample_interval == 0:
            print(f"Epoch {epoch}, D Loss: {d_loss[0]:.4f}, D Acc: {100 * d_loss[1]:.2f}%, G Loss: {g_loss:.4f}")
            plot_generated_samples(epoch, generator)


# Start training
train_gan(epochs=500, batch_size=32, sample_interval=100)
