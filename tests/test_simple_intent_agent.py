#!/usr/bin/env python3
"""
Simple Intent Agent Test

Basic test for the simple intent agent that follows the same pattern as p1_model_selection.py
but much simpler. Uses Cerebras + Qwen for testing.

Run: python tests/test_simple_intent_agent.py
"""

import os
import sys
import json
import time
import requests
import subprocess
import atexit
import platform
import signal
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

# Ports
SIMULATOR_PORT = 8004
SIMPLE_INTENT_PORT = 8050

# Global processes
running_processes = []

def cleanup_existing_processes():
    """Clean up any existing processes that might conflict."""
    print("🧹 Cleaning up existing processes...")
    
    for port in [SIMULATOR_PORT, SIMPLE_INTENT_PORT]:
        try:
            if platform.system() != "Windows":
                cmd = f"lsof -ti:{port}"
                try:
                    pid = subprocess.check_output(cmd, shell=True).decode().strip()
                    if pid:
                        subprocess.call(f"kill -9 {pid}", shell=True)
                        print(f"   Killed process on port {port}")
                except subprocess.CalledProcessError:
                    pass
        except Exception as e:
            print(f"Error killing process on port {port}: {e}")
    
    time.sleep(2)

def start_processes():
    """Start simulator and simple intent agent."""
    global running_processes
    processes = []
    
    # Set environment variables for OpenRouter + Qwen
    env = os.environ.copy()
    env["LLM_PROVIDER"] = "openrouter"
    env["MAESTRO_MODEL_NAME"] = "qwen/qwen3-235b-a22b"  # Using Qwen from model_cards.py
    env["SIMPLE_INTENT_AGENT_PORT"] = str(SIMPLE_INTENT_PORT)
    
    print("🚀 Starting infrastructure simulator...")
    simulator_process = subprocess.Popen(
        ["python", "-m", "infrastructure_simulator.simulator", f"--port={SIMULATOR_PORT}"],
        stdout=open("logs/test_simulator.log", "w"),
        stderr=subprocess.STDOUT,
        env=env
    )
    processes.append(("simulator", simulator_process))
    
    # Wait for simulator
    time.sleep(5)
    
    print("🤖 Starting simple intent agent...")
    intent_process = subprocess.Popen(
        ["python", "-m", "agents.simple_intent_agent.server"],
        stdout=open("logs/test_simple_intent.log", "w"), 
        stderr=subprocess.STDOUT,
        env=env
    )
    processes.append(("simple_intent", intent_process))
    
    running_processes = processes
    return processes

def stop_processes(processes):
    """Stop all running processes."""
    print("🛑 Stopping all processes...")
    for name, process in processes:
        print(f"   Stopping {name} (PID: {process.pid})")
        try:
            process.terminate()
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            print(f"   Force killing {name}...")
            process.kill()
        except Exception as e:
            print(f"   Error stopping {name}: {e}")

def wait_for_services():
    """Wait for services to be ready."""
    print("⏳ Waiting for services to start...")
    
    services = [
        ("Simulator", SIMULATOR_PORT),
        ("Simple Intent Agent", SIMPLE_INTENT_PORT)
    ]
    
    for name, port in services:
        ready = False
        for attempt in range(30):  # 30 second timeout
            try:
                response = requests.get(f"http://localhost:{port}/health", timeout=2)
                if response.status_code == 200:
                    print(f"✅ {name} is ready")
                    ready = True
                    break
            except:
                pass
            
            if attempt % 5 == 0:
                print(f"   Waiting for {name}... (attempt {attempt + 1}/30)")
            time.sleep(1)
        
        if not ready:
            print(f"❌ {name} failed to start")
            return False
    
    return True

def initialize_simulator():
    """Initialize simulator with basic state."""
    print("🏗️ Initializing simulator...")
    
    basic_state = {
        "edge": {
            "nodes": [
                {
                    "id": "edge-0",
                    "status": "online", 
                    "cores": {"total": 4.0, "used": 0.0},
                    "memory": {"total": 8.0, "used": 0.0},
                    "storage": {"total": 50.0, "used": 0.0},
                    "energy": {
                        "idle_watts": 10,
                        "max_watts": 35,
                        "current_watts": 10,
                        "cumulative_kwh": 0.0
                    }
                }
            ]
        },
        "fog": {"nodes": []},
        "cloud": {"nodes": []},
        "services": []
    }
    
    try:
        response = requests.post(
            f"http://localhost:{SIMULATOR_PORT}/initialize",
            json=basic_state,
            timeout=10
        )
        
        if response.status_code == 200:
            print("✅ Simulator initialized")
            return True
        else:
            print(f"❌ Failed to initialize simulator: {response.text}")
            return False
            
    except Exception as e:
        print(f"❌ Error initializing simulator: {e}")
        return False

def test_intent_agent():
    """Test the simple intent agent with various requests."""
    print("\n" + "="*60)
    print("🧪 TESTING SIMPLE INTENT AGENT")
    print("="*60)
    
    test_requests = [
        "Deploy nginx service with 2 CPU cores on edge-0",
        "Scale up database service to 3 replicas",
        "Check the status of all services",
        "Migrate web-service from edge-0 to cloud-0",
        "Start monitoring service with 4GB memory"
    ]
    
    results = []
    
    for i, request in enumerate(test_requests, 1):
        print(f"\n📝 Test {i}: {request}")
        print("-" * 50)
        
        try:
            # Make API call to simple intent agent
            start_time = time.time()
            response = requests.post(
                f"http://localhost:{SIMPLE_INTENT_PORT}/process",
                json={"user_request": request},
                timeout=30
            )
            end_time = time.time()
            
            if response.status_code == 200:
                data = response.json()
                
                # Extract key information
                status = data.get("status", "unknown")
                summary = data.get("summary", "No summary")
                output = data.get("output", {})
                intent_type = output.get("intent_type", "unknown")
                next_agent = output.get("next_agent", "unknown")
                service_config = output.get("service_config", {})
                
                print(f"✅ SUCCESS ({end_time - start_time:.2f}s)")
                print(f"   Status: {status}")
                print(f"   Intent: {intent_type}")
                print(f"   Next Agent: {next_agent}")
                print(f"   Summary: {summary}")
                
                if service_config:
                    print(f"   Service Config:")
                    for key, value in service_config.items():
                        print(f"     - {key}: {value}")
                
                results.append({
                    "request": request,
                    "success": True,
                    "intent_type": intent_type,
                    "response_time": end_time - start_time,
                    "data": data
                })
                
            else:
                print(f"❌ FAILED: HTTP {response.status_code}")
                print(f"   Response: {response.text}")
                results.append({
                    "request": request,
                    "success": False,
                    "error": f"HTTP {response.status_code}",
                    "response_time": end_time - start_time
                })
                
        except Exception as e:
            print(f"❌ ERROR: {e}")
            results.append({
                "request": request,
                "success": False,
                "error": str(e),
                "response_time": 0
            })
    
    return results

def test_health_endpoints():
    """Test health endpoints."""
    print("\n🏥 Testing health endpoints...")
    
    endpoints = [
        ("Simulator", SIMULATOR_PORT),
        ("Simple Intent Agent", SIMPLE_INTENT_PORT)
    ]
    
    for name, port in endpoints:
        try:
            response = requests.get(f"http://localhost:{port}/health", timeout=5)
            if response.status_code == 200:
                data = response.json()
                print(f"✅ {name}: {data}")
            else:
                print(f"❌ {name}: HTTP {response.status_code}")
        except Exception as e:
            print(f"❌ {name}: {e}")

def test_catalog_endpoint():
    """Test the catalog endpoint."""
    print("\n📚 Testing catalog endpoint...")
    
    try:
        response = requests.get(f"http://localhost:{SIMPLE_INTENT_PORT}/catalog", timeout=5)
        if response.status_code == 200:
            catalog = response.json()
            print("✅ Service catalog:")
            for category, services in catalog.items():
                print(f"   {category}: {services}")
        else:
            print(f"❌ Catalog failed: HTTP {response.status_code}")
    except Exception as e:
        print(f"❌ Catalog error: {e}")

def cleanup_and_exit():
    """Cleanup function for atexit."""
    global running_processes
    if running_processes:
        stop_processes(running_processes)

def main():
    """Main test function."""
    # Register cleanup
    atexit.register(cleanup_and_exit)
    
    print("🚀 Simple Intent Agent Test")
    print("Using: OpenRouter + Qwen 3 235B A22B")
    print("="*60)
    
    # Create logs directory
    os.makedirs("logs", exist_ok=True)
    
    # Clean up any existing processes
    cleanup_existing_processes()
    
    # Start services
    processes = start_processes()
    
    try:
        # Wait for services to be ready
        if not wait_for_services():
            print("❌ Services failed to start")
            return False
        
        # Initialize simulator
        if not initialize_simulator():
            print("❌ Simulator initialization failed")
            return False
        
        # Test health endpoints
        test_health_endpoints()
        
        # Test catalog endpoint
        test_catalog_endpoint()
        
        # Run main tests
        results = test_intent_agent()
        
        # Summary
        print("\n" + "="*60)
        print("📊 TEST SUMMARY")
        print("="*60)
        
        successful_tests = [r for r in results if r["success"]]
        failed_tests = [r for r in results if not r["success"]]
        
        print(f"✅ Successful tests: {len(successful_tests)}/{len(results)}")
        print(f"❌ Failed tests: {len(failed_tests)}")
        
        if successful_tests:
            avg_time = sum(r["response_time"] for r in successful_tests) / len(successful_tests)
            print(f"⏱️ Average response time: {avg_time:.2f}s")
            
            intent_types = [r["intent_type"] for r in successful_tests if "intent_type" in r]
            print(f"🎯 Intent types detected: {set(intent_types)}")
        
        if failed_tests:
            print(f"\n❌ Failed test details:")
            for test in failed_tests:
                print(f"   - {test['request'][:50]}... → {test.get('error', 'Unknown error')}")
        
        print(f"\n📁 Logs saved to:")
        print(f"   - logs/test_simulator.log")
        print(f"   - logs/test_simple_intent.log")
        
        return len(failed_tests) == 0
        
    except KeyboardInterrupt:
        print("\n⚠️ Test interrupted by user")
        return False
    except Exception as e:
        print(f"\n❌ Unexpected error: {e}")
        return False
    finally:
        # Clean up
        stop_processes(processes)

if __name__ == "__main__":
    success = main()
    exit(0 if success else 1)