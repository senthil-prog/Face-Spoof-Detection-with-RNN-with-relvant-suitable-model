from data_loader import DataLoader
from model import FaceSpoofDetector
from train import ModelTrainer
from evaluate import ModelEvaluator

def main():
    print("Face Spoof Detection with RNN - Starting...")
    print("=" * 50)
    
    # Step 1: Initialize data loader
    print("Step 1: Initializing data loader...")
    data_loader = DataLoader(sequence_length=10, img_size=(64, 64))  # Smaller for demo
    
    # Step 2: Download/create dataset
    print("Step 2: Preparing dataset...")
    data_loader.download_sample_data()
    
    # Step 3: Load and split data
    print("Step 3: Loading and splitting data...")
    train_data, val_data, test_data = data_loader.prepare_data_splits()
    
    # Step 4: Build models
    print("Step 4: Building models...")
    detector = FaceSpoofDetector(sequence_length=10, img_height=64, img_width=64)
    
    # Build different model architectures
    models = {
        'cnn_rnn': detector.build_cnn_rnn_model(),
        'simple_rnn': detector.build_simple_rnn_model(),
        'gru': detector.build_gru_model()
    }
    
    # Step 5: Train and evaluate models
    results = {}
    
    for model_name, model in models.items():
        print(f"\nStep 5.{len(results)+1}: Training {model_name} model...")
        
        # Compile model
        model = detector.compile_model(model)
        
        # Display model summary
        print(f"\n{model_name.upper()} Model Summary:")
        model.summary()
        
        # Train model
        trainer = ModelTrainer(model, model_name)
        history = trainer.train(train_data, val_data, epochs=20, batch_size=8)
        
        # Plot training history
        trainer.plot_training_history()
        
        # Evaluate model
        evaluator = ModelEvaluator(model, model_name)
        results[model_name] = evaluator.evaluate(test_data)
        
        print(f"\n{model_name} training and evaluation completed!")
        print("-" * 30)
    
    # Step 6: Compare models
    print("\nStep 6: Model Comparison:")
    print("=" * 50)
    
    for model_name, metrics in results.items():
        print(f"{model_name.upper()}:")
        print(f"  Accuracy:  {metrics['accuracy']:.4f}")
        print(f"  Precision: {metrics['precision']:.4f}")
        print(f"  Recall:    {metrics['recall']:.4f}")
        print(f"  Loss:      {metrics['loss']:.4f}")
        print()
    
    # Find best model
    best_model = max(results.keys(), key=lambda x: results[x]['accuracy'])
    print(f"Best performing model: {best_model.upper()}")
    print(f"Best accuracy: {results[best_model]['accuracy']:.4f}")
    
    print("\nTraining completed! Check the 'models' directory for saved models and plots.")

if __name__ == "__main__":
    main()