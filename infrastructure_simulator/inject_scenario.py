#!/usr/bin/env python3
"""
Script to inject scenarios into a running Infrastructure Simulator instance.
"""

import argparse
import requests
import sys
import json
from infrastructure_simulator import list_scenarios

def main():
    """Inject a scenario into the running simulator"""
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='Inject a scenario into the running simulator')
    parser.add_argument('scenario', type=str, help='Scenario to inject')
    parser.add_argument('--events-only', action='store_true', help='Only inject events, don\'t reset infrastructure')
    parser.add_argument('--host', type=str, default='localhost', help='Host where simulator is running')
    parser.add_argument('--port', type=int, default=5500, help='Port where simulator is running')
    args = parser.parse_args()
    
    # Check if scenario exists
    available_scenarios = list_scenarios()
    if args.scenario not in available_scenarios:
        print(f"Error: Scenario '{args.scenario}' not found")
        print(f"Available scenarios: {', '.join(available_scenarios)}")
        sys.exit(1)
    
    # Create API URL
    url = f"http://{args.host}:{args.port}/inject"
    
    # Prepare data
    data = {
        "scenario": args.scenario,
        "event_only": args.events_only
    }
    
    # Make API request
    try:
        response = requests.post(url, json=data)
        
        # Parse response
        result = response.json()
        
        if response.status_code == 200:
            print(f"Success: {result['message']}")
            sys.exit(0)
        else:
            print(f"Error: {result['message']}")
            sys.exit(1)
    
    except requests.exceptions.ConnectionError:
        print(f"Error: Could not connect to simulator at {url}")
        print("Make sure the simulator is running and the host/port are correct")
        sys.exit(1)
    except Exception as e:
        print(f"Error: {str(e)}")
        sys.exit(1)

if __name__ == "__main__":
    main() 