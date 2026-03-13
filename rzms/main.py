"""
Main application entry point for the Red Zone Monitoring System.

This module will contain the main application logic and CLI interface
once all components are implemented.
"""

import argparse
import sys
from pathlib import Path

from .utils.logging import setup_logger
from .utils.config import load_config, create_default_config, save_config


def main():
    """Main application entry point."""
    parser = argparse.ArgumentParser(
        description="Red Zone Monitoring System - Industrial Safety Monitoring"
    )
    parser.add_argument(
        "--config", 
        type=str, 
        default="config.json",
        help="Path to configuration file"
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        help="Logging level"
    )
    parser.add_argument(
        "--create-config",
        action="store_true",
        help="Create default configuration file and exit"
    )
    
    args = parser.parse_args()
    
    # Set up logging
    logger = setup_logger("rzms", level=args.log_level)
    
    # Create default config if requested
    if args.create_config:
        config = create_default_config()
        if save_config(config, args.config):
            logger.info(f"Default configuration saved to {args.config}")
            return 0
        else:
            logger.error(f"Failed to save configuration to {args.config}")
            return 1
    
    # Load configuration
    config = load_config(args.config)
    if config is None:
        logger.warning(f"Could not load config from {args.config}, using defaults")
        config = create_default_config()
    
    logger.info("Red Zone Monitoring System starting...")
    logger.info(f"Configuration: {args.config}")
    logger.info(f"Log level: {args.log_level}")
    
    # TODO: Initialize and run the main system
    # This will be implemented in task 14-15
    logger.info("System initialization complete")
    logger.info("Main application loop not yet implemented")
    logger.info("Run 'python -m rzms --create-config' to create a default configuration")
    
    return 0


if __name__ == "__main__":
    sys.exit(main())