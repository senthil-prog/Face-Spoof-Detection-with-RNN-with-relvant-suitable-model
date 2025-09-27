import os
import warnings
import numpy as np

# Suppress warnings
warnings.filterwarnings('ignore')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

try:
    import tensorflow as tf
    from tensorflow.keras.models import Sequential, Model
    from tensorflow.keras.layers import (
        LSTM, GRU, Dense, Dropout, BatchNormalization,
        TimeDistributed, Conv2D, MaxPooling2D, Flatten,
        Input, Bidirectional, GlobalAveragePooling2D
    )
    from tensorflow.keras.optimizers import Adam
    from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
    from tensorflow.keras.regularizers import l2
except ImportError as e:
    print(f"TensorFlow import error: {e}")
    print("Installing TensorFlow...")
    import subprocess
    subprocess.check_call(["pip", "install", "tensorflow>=2.13.0"])
    
    import tensorflow as tf
    from tensorflow.keras.models import Sequential, Model
    from tensorflow.keras.layers import (
        LSTM, GRU, Dense, Dropout, BatchNormalization,
        TimeDistributed, Conv2D, MaxPooling2D, Flatten,
        Input, Bidirectional, GlobalAveragePooling2D
    )
    from tensorflow.keras.optimizers import Adam
    from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
    from tensorflow.keras.regularizers import l2

# Set memory growth for GPU if available
try:
    gpus = tf.config.experimental.list_physical_devices('GPU')
    if gpus:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print(f"GPU available: {len(gpus)} device(s)")
    else:
        print("No GPU available, using CPU")
except Exception as e:
    print(f"GPU configuration warning: {e}")

class FaceSpoofDetector:
    def __init__(self, sequence_length=10, img_height=64, img_width=64, channels=3):
        self.sequence_length = sequence_length
        self.img_height = img_height
        self.img_width = img_width
        self.channels = channels
        self.input_shape = (sequence_length, img_height, img_width, channels)
        
        print(f"FaceSpoofDetector initialized:")
        print(f"  Input shape: {self.input_shape}")
        print(f"  Sequence length: {sequence_length}")
        print(f"  Image size: {img_height}x{img_width}")
        print(f"  Channels: {channels}")
    
    def build_cnn_rnn_model(self):
        """Build CNN-RNN hybrid model for face spoof detection"""
        print("Building CNN-RNN hybrid model...")
        
        try:
            # Input layer
            input_layer = Input(shape=self.input_shape, name='input_sequences')
            
            # CNN feature extraction for each frame
            # Reduced complexity for smaller input size
            cnn_model = Sequential([
                Conv2D(16, (3, 3), activation='relu', padding='same', 
                      kernel_regularizer=l2(0.001), name='conv1'),
                BatchNormalization(name='bn1'),
                MaxPooling2D((2, 2), name='pool1'),
                
                Conv2D(32, (3, 3), activation='relu', padding='same',
                      kernel_regularizer=l2(0.001), name='conv2'),
                BatchNormalization(name='bn2'),
                MaxPooling2D((2, 2), name='pool2'),
                
                Conv2D(64, (3, 3), activation='relu', padding='same',
                      kernel_regularizer=l2(0.001), name='conv3'),
                BatchNormalization(name='bn3'),
                GlobalAveragePooling2D(name='gap'),
                
                Dense(128, activation='relu', kernel_regularizer=l2(0.001), name='dense_cnn1'),
                Dropout(0.4, name='dropout_cnn1'),
                Dense(64, activation='relu', kernel_regularizer=l2(0.001), name='dense_cnn2'),
                Dropout(0.3, name='dropout_cnn2')
            ], name='cnn_feature_extractor')
            
            # Apply CNN to each frame in the sequence
            cnn_features = TimeDistributed(cnn_model, name='time_distributed_cnn')(input_layer)
            
            # RNN layers for temporal modeling
            lstm_out = Bidirectional(
                LSTM(64, return_sequences=True, dropout=0.3, recurrent_dropout=0.2),
                name='bidirectional_lstm1'
            )(cnn_features)
            
            lstm_out = Bidirectional(
                LSTM(32, dropout=0.3, recurrent_dropout=0.2),
                name='bidirectional_lstm2'
            )(lstm_out)
            
            # Classification layers
            dense_out = Dense(64, activation='relu', 
                            kernel_regularizer=l2(0.001), name='dense1')(lstm_out)
            dense_out = BatchNormalization(name='bn_dense1')(dense_out)
            dense_out = Dropout(0.4, name='dropout_dense1')(dense_out)
            
            dense_out = Dense(32, activation='relu', 
                            kernel_regularizer=l2(0.001), name='dense2')(dense_out)
            dense_out = BatchNormalization(name='bn_dense2')(dense_out)
            dense_out = Dropout(0.3, name='dropout_dense2')(dense_out)
            
            # Output layer
            output = Dense(2, activation='softmax', name='output')(dense_out)
            
            model = Model(inputs=input_layer, outputs=output, name='CNN_RNN_Model')
            
            print(f"CNN-RNN model created successfully!")
            return model
            
        except Exception as e:
            print(f"Error building CNN-RNN model: {e}")
            raise
    
    def build_simple_rnn_model(self):
        """Build a simpler RNN model for comparison"""
        print("Building Simple RNN model...")
        
        try:
            model = Sequential([
                # Flatten each frame
                TimeDistributed(Flatten(), input_shape=self.input_shape, name='flatten_frames'),
                
                # RNN layers
                LSTM(64, return_sequences=True, dropout=0.3, recurrent_dropout=0.2,
                    kernel_regularizer=l2(0.001), name='lstm1'),
                LSTM(32, dropout=0.3, recurrent_dropout=0.2,
                    kernel_regularizer=l2(0.001), name='lstm2'),
                
                # Dense layers
                Dense(64, activation='relu', kernel_regularizer=l2(0.001), name='dense1'),
                BatchNormalization(name='bn1'),
                Dropout(0.4, name='dropout1'),
                
                Dense(32, activation='relu', kernel_regularizer=l2(0.001), name='dense2'),
                Dropout(0.3, name='dropout2'),
                
                # Output
                Dense(2, activation='softmax', name='output')
            ], name='Simple_RNN_Model')
            
            print(f"Simple RNN model created successfully!")
            return model
            
        except Exception as e:
            print(f"Error building Simple RNN model: {e}")
            raise
    
    def build_gru_model(self):
        """Build GRU-based model"""
        print("Building GRU model...")
        
        try:
            model = Sequential([
                TimeDistributed(Flatten(), input_shape=self.input_shape, name='flatten_frames'),
                
                # GRU layers
                Bidirectional(GRU(64, return_sequences=True, dropout=0.3, recurrent_dropout=0.2,
                                 kernel_regularizer=l2(0.001)), name='bidirectional_gru1'),
                GRU(32, dropout=0.3, recurrent_dropout=0.2,
                   kernel_regularizer=l2(0.001), name='gru2'),
                
                # Dense layers
                Dense(64, activation='relu', kernel_regularizer=l2(0.001), name='dense1'),
                BatchNormalization(name='bn1'),
                Dropout(0.4, name='dropout1'),
                
                Dense(32, activation='relu', kernel_regularizer=l2(0.001), name='dense2'),
                Dropout(0.3, name='dropout2'),
                
                Dense(2, activation='softmax', name='output')
            ], name='GRU_Model')
            
            print(f"GRU model created successfully!")
            return model
            
        except Exception as e:
            print(f"Error building GRU model: {e}")
            raise
    
    def compile_model(self, model, learning_rate=0.001):
        """Compile the model with optimizer and metrics"""
        print(f"Compiling model: {model.name}")
        print(f"Learning rate: {learning_rate}")
        
        try:
            optimizer = Adam(learning_rate=learning_rate, clipnorm=1.0)
            
            model.compile(
                optimizer=optimizer,
                loss='categorical_crossentropy',
                metrics=['accuracy', 
                        tf.keras.metrics.Precision(name='precision'),
                        tf.keras.metrics.Recall(name='recall'),
                        tf.keras.metrics.AUC(name='auc')]
            )
            
            print(f"Model {model.name} compiled successfully!")
            return model
            
        except Exception as e:
            print(f"Error compiling model: {e}")
            raise
    
    def get_callbacks(self, model_name='face_spoof_model'):
        """Get training callbacks"""
        print(f"Setting up callbacks for {model_name}...")
        
        try:
            # Ensure models directory exists
            os.makedirs('models', exist_ok=True)
            
            callbacks = [
                EarlyStopping(
                    monitor='val_loss',
                    patience=8,
                    restore_best_weights=True,
                    verbose=1,
                    mode='min'
                ),
                ModelCheckpoint(
                    filepath=f'models/{model_name}_best.h5',
                    monitor='val_accuracy',
                    save_best_only=True,
                    save_weights_only=False,
                    verbose=1,
                    mode='max'
                ),
                ReduceLROnPlateau(
                    monitor='val_loss',
                    factor=0.5,
                    patience=4,
                    min_lr=1e-7,
                    verbose=1,
                    mode='min'
                )
            ]
            
            print(f"Callbacks configured: EarlyStopping, ModelCheckpoint, ReduceLROnPlateau")
            return callbacks
            
        except Exception as e:
            print(f"Error setting up callbacks: {e}")
            raise
    
    def get_model_summary(self, model):
        """Get detailed model summary"""
        try:
            print(f"\n{'='*60}")
            print(f"MODEL SUMMARY: {model.name}")
            print(f"{'='*60}")
            model.summary()
            
            # Count parameters
            total_params = model.count_params()
            trainable_params = sum([tf.keras.backend.count_params(w) for w in model.trainable_weights])
            non_trainable_params = total_params - trainable_params
            
            print(f"\nModel Parameters:")
            print(f"  Total parameters: {total_params:,}")
            print(f"  Trainable parameters: {trainable_params:,}")
            print(f"  Non-trainable parameters: {non_trainable_params:,}")
            print(f"{'='*60}")
            
        except Exception as e:
            print(f"Error getting model summary: {e}")
    
    def save_model_architecture(self, model, filename=None):
        """Save model architecture to file"""
        try:
            if filename is None:
                filename = f"models/{model.name}_architecture.txt"
            
            with open(filename, 'w') as f:
                model.summary(print_fn=lambda x: f.write(x + '\n'))
            
            print(f"Model architecture saved to: {filename}")
            
        except Exception as e:
            print(f"Error saving model architecture: {e}")

def test_model_building():
    """Test function to verify model building works"""
    print("Testing model building...")
    
    try:
        detector = FaceSpoofDetector(sequence_length=5, img_height=32, img_width=32)
        
        # Test each model
        models = ['cnn_rnn', 'simple_rnn', 'gru']
        
        for model_name in models:
            print(f"\nTesting {model_name} model...")
            
            if model_name == 'cnn_rnn':
                model = detector.build_cnn_rnn_model()
            elif model_name == 'simple_rnn':
                model = detector.build_simple_rnn_model()
            elif model_name == 'gru':
                model = detector.build_gru_model()
            
            # Compile model
            model = detector.compile_model(model)
            
            # Test with dummy data
            dummy_input = np.random.random((1, 5, 32, 32, 3))
            output = model.predict(dummy_input, verbose=0)
            
            print(f"✓ {model_name} model test passed! Output shape: {output.shape}")
            
            # Clean up
            del model
            tf.keras.backend.clear_session()
        
        print("\n✓ All model tests passed!")
        
    except Exception as e:
        print(f"✗ Model test failed: {e}")
        raise

if __name__ == "__main__":
    # Run test if this file is executed directly
    test_model_building()