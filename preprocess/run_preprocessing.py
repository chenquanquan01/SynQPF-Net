"""
SynQPF-Net Data Preprocessing Workflow
========================================

This script orchestrates the complete data preprocessing pipeline for SynQPF-Net.
The pipeline processes GraphCast forecast data and CLDAS observation data to create
training-ready samples for precipitation forecasting.

Pipeline Steps:
1. GraphCast Data Processing
   - Slice raw GraphCast global forecast data
   - Combine into 6 timesteps, 10 channels
2. CLDAS Observation Data Processing
   - Slice raw CLDAS precipitation observation data
   - Combine into 6 timesteps, 1 channel
3. CLDAS Label Data Processing
   - Generate labels for prediction timesteps
4. Sample Filtering
   - Filter precipitation samples based on threshold

Author: SynQPF-Net Team
"""

import os
import sys
import time
import logging
from datetime import datetime

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('preprocessing.log'),
        logging.StreamHandler(sys.stdout)
    ]
)

logger = logging.getLogger(__name__)


class PreprocessingPipeline:
    """
    Complete data preprocessing pipeline for SynQPF-Net
    """
    
    def __init__(self, skip_steps=None):
        """
        Initialize the preprocessing pipeline
        
        Args:
            skip_steps (list): List of step numbers to skip (e.g., [1, 2])
        """
        self.skip_steps = skip_steps or []
        self.start_time = time.time()
        
    def run_step(self, step_num, step_name, script_name):
        """
        Execute a preprocessing step
        
        Args:
            step_num (int): Step number
            step_name (str): Description of the step
            script_name (str): Python script to execute
        """
        if step_num in self.skip_steps:
            logger.info(f"Step {step_num}: {step_name} - SKIPPED")
            return True
            
        logger.info(f"\n{'='*70}")
        logger.info(f"Step {step_num}: {step_name}")
        logger.info(f"{'='*70}")
        
        step_start = time.time()
        
        try:
            # Import and run the script as a module
            script_path = os.path.join(os.path.dirname(__file__), script_name)
            
            if not os.path.exists(script_path):
                logger.error(f"Script not found: {script_path}")
                return False
            
            logger.info(f"Executing: {script_name}")
            
            # Execute the script
            with open(script_path) as f:
                exec(f.read(), {'__name__': '__main__'})
            
            step_time = time.time() - step_start
            logger.info(f"Step {step_num} completed in {step_time:.2f} seconds")
            return True
            
        except Exception as e:
            logger.error(f"Error in Step {step_num}: {str(e)}")
            logger.exception("Detailed error traceback:")
            return False
    
    def run(self):
        """
        Execute the complete preprocessing pipeline
        """
        logger.info("\n" + "="*70)
        logger.info("SynQPF-Net Data Preprocessing Pipeline")
        logger.info("="*70)
        logger.info(f"Start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        
        steps = [
            (1, "GraphCast Data Slicing", "handle_Graphcast_nc.py"),
            (2, "GraphCast Data Combination", "combined_GraphCast_npy.py"),
            (3, "CLDAS Observation Data Slicing", "handle_precip_obs.py"),
            (4, "CLDAS Observation Data Combination", "combined_Obs_npy.py"),
            (5, "Label Data Generation", "combined_label.py"),
            (6, "Sample Filtering", "precipitation_samples.py")
        ]
        
        success_count = 0
        
        for step_num, step_name, script_name in steps:
            success = self.run_step(step_num, step_name, script_name)
            if success:
                success_count += 1
            else:
                logger.error(f"\nPipeline failed at Step {step_num}: {step_name}")
                logger.info(f"Successfully completed {success_count}/{len(steps)} steps")
                return False
        
        total_time = time.time() - self.start_time
        logger.info("\n" + "="*70)
        logger.info("Pipeline Execution Summary")
        logger.info("="*70)
        logger.info(f"Total steps: {len(steps)}")
        logger.info(f"Successful: {success_count}")
        logger.info(f"Failed: {len(steps) - success_count}")
        logger.info(f"Total execution time: {total_time:.2f} seconds ({total_time/60:.2f} minutes)")
        logger.info(f"End time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        
        return True


def check_data_directories():
    """
    Check if required data directories exist
    """
    required_dirs = [
        './Data/Graphcast',
        './Data/Obs'
    ]
    
    logger.info("\nChecking required data directories...")
    all_exist = True
    
    for dir_path in required_dirs:
        if os.path.exists(dir_path):
            file_count = len([f for f in os.listdir(dir_path) if f.endswith('.nc')])
            logger.info(f"✓ {dir_path} - Found {file_count} .nc files")
        else:
            logger.warning(f"✗ {dir_path} - NOT FOUND")
            all_exist = False
    
    return all_exist


def create_output_directories():
    """
    Create necessary output directories
    """
    output_dirs = [
        './Graphcast_slice',
        './Graphcast_npy',
        './Obs_slice',
        './Obs_npy',
        './Label_npy',
        './Train_data/Obs_merge',
        './Train_data/GraphCast_merge',
        './Train_data/Label_merge'
    ]
    
    logger.info("\nCreating output directories...")
    
    for dir_path in output_dirs:
        os.makedirs(dir_path, exist_ok=True)
        logger.info(f"✓ {dir_path}")


def main():
    """
    Main entry point for the preprocessing pipeline
    """
    import argparse
    
    parser = argparse.ArgumentParser(
        description='SynQPF-Net Data Preprocessing Pipeline',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run the complete pipeline
  python run_preprocessing.py
  
  # Skip specific steps (e.g., skip steps 1 and 2)
  python run_preprocessing.py --skip 1 2
  
  # Run only step 6 (assuming previous steps are complete)
  python run_preprocessing.py --skip 1 2 3 4 5
        """
    )
    
    parser.add_argument(
        '--skip',
        type=int,
        nargs='+',
        default=[],
        help='Steps to skip (e.g., --skip 1 2 3)'
    )
    
    parser.add_argument(
        '--no-check',
        action='store_true',
        help='Skip data directory checks'
    )
    
    args = parser.parse_args()
    
    # Check data directories
    if not args.no_check:
        if not check_data_directories():
            logger.warning("\nWarning: Some required data directories are missing!")
            response = input("Continue anyway? (y/n): ")
            if response.lower() != 'y':
                logger.info("Preprocessing cancelled by user")
                return
    
    # Create output directories
    create_output_directories()
    
    # Run the pipeline
    pipeline = PreprocessingPipeline(skip_steps=args.skip)
    success = pipeline.run()
    
    if success:
        logger.info("\n✓ Preprocessing pipeline completed successfully!")
        sys.exit(0)
    else:
        logger.error("\n✗ Preprocessing pipeline failed!")
        sys.exit(1)


if __name__ == "__main__":
    main()

