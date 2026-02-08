#!/usr/bin/env python3
"""
AI-Driven Cybersecurity Threat Detection System
=================================================
Main entry point for the application.

This script provides CLI commands for:
- Starting the web server
- Training ML models
- Extracting features from datasets
- Analyzing individual files
- Running demos

Usage:
    python main.py --serve              # Start web server
    python main.py --train              # Train models on dataset
    python main.py --analyze file.exe   # Analyze single file
    python main.py --demo               # Run demo with sample data
    
BTech Major Project - Cybersecurity Threat Detection
"""

import argparse
import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))


def main():
    """Main entry point with CLI argument parsing."""
    parser = argparse.ArgumentParser(
        description="AI Threat Detection System - Malware Classification",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --serve                     Start the web server
  python main.py --serve --port 5000         Start server on custom port
  python main.py --train --data data/features/dataset.csv
  python main.py --analyze suspicious.exe    Analyze a file
  python main.py --demo                      Run demonstration
        """
    )
    
    # Mode arguments
    parser.add_argument(
        "--serve", "-s",
        action="store_true",
        help="Start the web server"
    )
    parser.add_argument(
        "--train", "-t",
        action="store_true",
        help="Train ML models on dataset"
    )
    parser.add_argument(
        "--extract", "-e",
        action="store_true",
        help="Extract features from dataset directory"
    )
    parser.add_argument(
        "--analyze", "-a",
        type=str,
        metavar="FILE",
        help="Analyze a single executable file"
    )
    parser.add_argument(
        "--demo", "-d",
        action="store_true",
        help="Run demo with synthetic data"
    )
    
    # Configuration arguments
    parser.add_argument(
        "--host",
        type=str,
        default="127.0.0.1",
        help="Server host (default: 127.0.0.1)"
    )
    parser.add_argument(
        "--port", "-p",
        type=int,
        default=8000,
        help="Server port (default: 8000)"
    )
    parser.add_argument(
        "--reload", "-r",
        action="store_true",
        help="Enable auto-reload for development"
    )
    parser.add_argument(
        "--data",
        type=str,
        help="Path to dataset CSV or directory"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="random_forest",
        choices=["logistic_regression", "decision_tree", "random_forest", "svm", "all"],
        help="Model to train (default: random_forest)"
    )
    parser.add_argument(
        "--output", "-o",
        type=str,
        help="Output path for results"
    )
    
    args = parser.parse_args()
    
    # Execute requested action
    if args.serve:
        run_server(args)
    elif args.train:
        run_training(args)
    elif args.extract:
        run_extraction(args)
    elif args.analyze:
        run_analysis(args)
    elif args.demo:
        run_demo(args)
    else:
        parser.print_help()


def run_server(args):
    """Start the FastAPI web server."""
    print("=" * 60)
    print("🛡️  AI Threat Detection System")
    print("=" * 60)
    print(f"\n🚀 Starting server on http://{args.host}:{args.port}")
    print(f"📖 API Documentation: http://{args.host}:{args.port}/docs")
    print(f"🖥️  Frontend: http://{args.host}:{args.port}")
    print("\nPress Ctrl+C to stop the server.\n")
    
    import uvicorn
    uvicorn.run(
        "backend.app:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        log_level="info"
    )


def run_training(args):
    """Train ML models on dataset."""
    print("=" * 60)
    print("🎓 Training ML Models")
    print("=" * 60)
    
    from ml_pipeline.preprocess import DataPreprocessor
    from ml_pipeline.train import ModelTrainer
    from ml_pipeline.evaluate import ModelEvaluator
    from backend.database import ModelMetricsRepository
    
    # Check for data
    if not args.data:
        print("\n⚠️  No dataset provided. Creating synthetic demo data...")
        from ml_pipeline.preprocess import create_sample_dataset
        demo_data_path = PROJECT_ROOT / "data" / "features" / "demo_dataset.csv"
        create_sample_dataset(demo_data_path, n_samples=500)
        data_path = demo_data_path
    else:
        data_path = Path(args.data)
        if not data_path.exists():
            print(f"❌ Dataset not found: {data_path}")
            sys.exit(1)
    
    print(f"\n📊 Loading data from: {data_path}")
    
    # Preprocess data
    preprocessor = DataPreprocessor(test_size=0.2)
    X_train, X_test, y_train, y_test = preprocessor.prepare_data(data_path)
    
    print(f"   Training samples: {len(X_train)}")
    print(f"   Test samples: {len(X_test)}")
    
    # Train models
    models_to_train = (
        ["logistic_regression", "decision_tree", "random_forest", "svm"]
        if args.model == "all"
        else [args.model]
    )
    
    print(f"\n🔧 Training models: {', '.join(models_to_train)}")
    
    trainer = ModelTrainer(models=models_to_train)
    results = trainer.train(X_train, y_train)
    
    print("\n📈 Training Results:")
    for model, res in results.items():
        print(f"   {model}: CV F1 = {res['cv_f1_score']:.4f}")
    
    # Evaluate on test set
    print("\n🧪 Evaluating on test set...")
    evaluator = ModelEvaluator()
    
    for model_name in models_to_train:
        model = trainer.get_model(model_name)
        metrics = evaluator.evaluate(model, X_test, y_test, model_name)
        print(f"\n   {model_name}:")
        print(f"      Accuracy:  {metrics['accuracy']:.4f}")
        print(f"      Precision: {metrics['precision']:.4f}")
        print(f"      Recall:    {metrics['recall']:.4f}")
        print(f"      F1-Score:  {metrics['f1_score']:.4f}")
    
    # Save models
    output_dir = PROJECT_ROOT / "models" / "trained_models"
    trainer.save_all_models(output_dir)
    
    # Save preprocessor
    preprocessor.save(output_dir / "preprocessor.joblib")
    
    # Save metrics to database
    metrics_repo = ModelMetricsRepository()
    for model_name in models_to_train:
        if model_name in evaluator.results:
            m = evaluator.results[model_name]["metrics"]
            metrics_repo.save_metrics(
                model_name=model_name,
                accuracy=m["accuracy"],
                precision=m["precision"],
                recall=m["recall"],
                f1_score=m["f1_score"],
                roc_auc=m.get("roc_auc", 0),
                training_samples=len(X_train)
            )
    
    # Save evaluation reports
    report_dir = PROJECT_ROOT / "models" / "model_metrics"
    for model_name in models_to_train:
        evaluator.evaluate(trainer.get_model(model_name), X_test, y_test, model_name)
        evaluator.save_report(report_dir, model_name)
    
    print(f"\n✅ Models saved to: {output_dir}")
    print(f"✅ Reports saved to: {report_dir}")
    
    # Show best model
    best_name, _ = trainer.get_best_model()
    print(f"\n🏆 Best model: {best_name}")


def run_extraction(args):
    """Extract features from dataset."""
    print("=" * 60)
    print("🔬 Feature Extraction")
    print("=" * 60)
    
    from feature_extraction.extractor import extract_dataset_features
    
    if not args.data:
        print("❌ Please provide a dataset directory with --data")
        print("   Expected structure:")
        print("   data/raw/")
        print("       malware/")
        print("           sample1.exe")
        print("       benign/")
        print("           sample2.exe")
        sys.exit(1)
    
    data_dir = Path(args.data)
    output_file = args.output or str(PROJECT_ROOT / "data" / "features" / "extracted_features.csv")
    
    print(f"\n📂 Processing: {data_dir}")
    
    df = extract_dataset_features(data_dir, output_file)
    
    print(f"\n✅ Features extracted for {len(df)} files")
    print(f"✅ Saved to: {output_file}")


def run_analysis(args):
    """Analyze a single file."""
    print("=" * 60)
    print("🔍 File Analysis")
    print("=" * 60)
    
    file_path = Path(args.analyze)
    
    if not file_path.exists():
        print(f"❌ File not found: {file_path}")
        sys.exit(1)
    
    print(f"\n📄 Analyzing: {file_path.name}")
    
    # Try to use trained model
    from ml_pipeline.predict import MalwarePredictor
    
    model_path = PROJECT_ROOT / "models" / "trained_models" / "random_forest.joblib"
    predictor = MalwarePredictor()
    
    if model_path.exists():
        predictor.load_model(model_path)
        print("✓ Using trained Random Forest model")
    else:
        print("⚠️  No trained model found - extracting features only")
    
    # Extract features
    from feature_extraction.extractor import extract_features_with_metadata
    
    result = extract_features_with_metadata(file_path)
    
    # Display metadata
    print(f"\n📊 File Information:")
    print(f"   SHA-256: {result['metadata']['sha256']}")
    print(f"   Size: {result['metadata']['file_size']:,} bytes")
    print(f"   Entropy: {result['metadata']['overall_entropy']:.4f}")
    print(f"   Likely Packed: {'Yes' if result['metadata']['is_likely_packed'] else 'No'}")
    
    # Run prediction if model available
    if predictor.model is not None:
        prediction = predictor.predict(file_path)
        
        print(f"\n🎯 Prediction:")
        print(f"   Classification: {prediction['prediction']}")
        print(f"   Confidence: {prediction['confidence']*100:.2f}%")
        
        if prediction['is_malware']:
            print("\n   ⚠️  WARNING: This file may be malicious!")
    
    # Save features if requested
    if args.output:
        from feature_extraction.extractor import save_features_json
        save_features_json(result['features'], args.output)
        print(f"\n✅ Features saved to: {args.output}")


def run_demo(args):
    """Run demonstration with synthetic data."""
    print("=" * 60)
    print("🎮 Demo Mode")
    print("=" * 60)
    
    print("\n1️⃣  Creating synthetic demo dataset...")
    from ml_pipeline.preprocess import create_sample_dataset
    demo_data_path = PROJECT_ROOT / "data" / "features" / "demo_dataset.csv"
    demo_data_path.parent.mkdir(parents=True, exist_ok=True)
    create_sample_dataset(demo_data_path, n_samples=200)
    print(f"   ✓ Created: {demo_data_path}")
    
    print("\n2️⃣  Training models on demo data...")
    
    # Quick training
    from ml_pipeline.preprocess import DataPreprocessor
    from ml_pipeline.train import ModelTrainer
    from ml_pipeline.evaluate import quick_evaluate
    
    preprocessor = DataPreprocessor()
    X_train, X_test, y_train, y_test = preprocessor.prepare_data(demo_data_path)
    
    trainer = ModelTrainer(models=["random_forest"])
    trainer.train(X_train, y_train, perform_cv=False)
    
    # Quick evaluation
    model = trainer.get_model("random_forest")
    metrics = quick_evaluate(model, X_test, y_test)
    
    print(f"   ✓ Model trained")
    print(f"   ✓ Test Accuracy: {metrics['accuracy']*100:.1f}%")
    
    # Save model
    output_dir = PROJECT_ROOT / "models" / "trained_models"
    trainer.save_model("random_forest", output_dir)
    preprocessor.save(output_dir / "preprocessor.joblib")
    print(f"   ✓ Model saved to: {output_dir}")
    
    print("\n3️⃣  Initializing database...")
    from backend.database import init_database
    init_database()
    print("   ✓ Database initialized")
    
    print("\n" + "=" * 60)
    print("✅ Demo setup complete!")
    print("=" * 60)
    print(f"\nRun 'python main.py --serve' to start the web server")
    print(f"Then open http://localhost:8000 in your browser")


if __name__ == "__main__":
    main()
