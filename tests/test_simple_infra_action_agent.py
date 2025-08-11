#!/usr/bin/env python3
"""
Simple Infrastructure Action Agent Test

Basic test for the simple infrastructure action agent that follows the same pattern as p1_model_selection.py
but much simpler. Uses Cerebras + Qwen for testing.

Run: python tests/test_simple_infra_action_agent.py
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
SIMPLE_INFRA_ACTION_PORT = 8053

# Global processes
running_processes = []

def cleanup_existing_processes():
    """Clean up any existing processes that might conflict."""
    print("🧹 Cleaning up existing processes...")
    
    for port in [SIMULATOR_PORT, SIMPLE_INFRA_ACTION_PORT]:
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
    """Start simulator and simple infrastructure action agent."""
    global running_processes
    processes = []
    
    # Set environment variables for OpenRouter + Qwen
    env = os.environ.copy()
    env["LLM_PROVIDER"] = "openrouter"
    env["MAESTRO_MODEL_NAME"] = "qwen/qwen3-235b-a22b"  # Using Qwen from model_cards.py
    env["SIMPLE_INFRA_ACTION_AGENT_PORT"] = str(SIMPLE_INFRA_ACTION_PORT)
    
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
    
    print("🏗️ Starting simple infrastructure action agent...")
    infra_process = subprocess.Popen(
        ["python", "-m", "agents.simple_infra_action_agent.server"],
        stdout=open("logs/test_simple_infra_action.log", "w"),
        stderr=subprocess.STDOUT,
        env=env
    )
    processes.append(("simple_infra_action", infra_process))
    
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
        ("Simple Infrastructure Action Agent", SIMPLE_INFRA_ACTION_PORT)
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
    """Initialize simulator with basic state for testing."""
    print("🏗️ Initializing simulator with test infrastructure...")
    
    # Create a more complex state for infrastructure action testing
    test_state = {
        "edge": {
            "nodes": [
                {
                    "id": "edge-0",
                    "status": "online",
                    "cores": {"total": 4.0, "used": 1.0},
                    "memory": {"total": 8.0, "used": 2.0},
                    "storage": {"total": 50.0, "used": 5.0},
                    "energy": {
                        "idle_watts": 10,
                        "max_watts": 35,
                        "current_watts": 15,
                        "cumulative_kwh": 0.1
                    }
                },
                {
                    "id": "edge-1", 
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
        "fog": {
            "nodes": [
                {
                    "id": "fog-0",
                    "status": "online",
                    "cores": {"total": 16.0, "used": 0.0},
                    "memory": {"total": 32.0, "used": 0.0},
                    "storage": {"total": 256.0, "used": 0.0},
                    "energy": {
                        "idle_watts": 40,
                        "max_watts": 120,
                        "current_watts": 40,
                        "cumulative_kwh": 0.0
                    }
                }
            ]
        },
        "cloud": {"nodes": []},
        "services": [
            {
                "id": "test-service-1",
                "type": "nginx",
                "status": "running",
                "placement": {"tier": "edge", "node_id": "edge-0"},
                "resources": {"cores": 1.0, "memory": 2.0, "storage": 5.0}
            }
        ]
    }
    
    try:
        response = requests.post(
            f"http://localhost:{SIMULATOR_PORT}/initialize",
            json=test_state,
            timeout=10
        )
        
        if response.status_code == 200:
            print("✅ Simulator initialized with test infrastructure")
            return True
        else:
            print(f"❌ Failed to initialize simulator: {response.text}")
            return False
            
    except Exception as e:
        print(f"❌ Error initializing simulator: {e}")
        return False

def test_infra_action_agent():
    """Test the simple infrastructure action agent with various orchestration plans."""
    print("\n" + "="*60)
    print("🧪 TESTING SIMPLE INFRASTRUCTURE ACTION AGENT")
    print("="*60)
    
    test_plans = [
        {
            "name": "Deploy New Service",
            "orchestration_plan": {
                "plan_id": "test-deploy-1",
                "plan_type": "deployment",
                "steps": [
                    {
                        "step_number": 1,
                        "action": "deploy",
                        "service_id": "new-web-service",
                        "target_node": "edge-1",
                        "resources": {"cores": 2.0, "memory": 4.0},
                        "reasoning": "Deploy web service to available edge node",
                        "confidence": 0.9
                    }
                ]
            }
        },
        {
            "name": "Scale Service",
            "orchestration_plan": {
                "plan_id": "test-scale-1", 
                "plan_type": "scaling",
                "steps": [
                    {
                        "step_number": 1,
                        "action": "scale",
                        "service_id": "test-service-1",
                        "target_node": "edge-0",
                        "resources": {"cores": 2.0, "memory": 4.0},
                        "reasoning": "Scale existing service to handle more load",
                        "confidence": 0.8
                    }
                ]
            }
        },
        {
            "name": "Migrate Service",
            "orchestration_plan": {
                "plan_id": "test-migrate-1",
                "plan_type": "migration", 
                "steps": [
                    {
                        "step_number": 1,
                        "action": "migrate",
                        "service_id": "test-service-1",
                        "source_node": "edge-0",
                        "target_node": "fog-0",
                        "reasoning": "Move service to fog node for better resources",
                        "confidence": 0.7
                    }
                ]
            }
        }
    ]
    
    results = []
    
    for i, test_plan in enumerate(test_plans, 1):
        plan_name = test_plan["name"]
        orchestration_plan = test_plan["orchestration_plan"]
        
        print(f"\n🔧 Test {i}: {plan_name}")
        print("-" * 50)
        
        try:
            # Make API call to simple infrastructure action agent
            start_time = time.time()
            response = requests.post(
                f"http://localhost:{SIMPLE_INFRA_ACTION_PORT}/process",
                json=orchestration_plan,
                timeout=60  # Longer timeout for infrastructure operations
            )
            end_time = time.time()
            
            if response.status_code == 200:
                data = response.json()
                
                # Extract key information
                status = data.get("status", "unknown")
                summary = data.get("summary", "No summary")
                output = data.get("output", {})
                
                print(f"✅ SUCCESS ({end_time - start_time:.2f}s)")
                print(f"   Status: {status}")
                print(f"   Summary: {summary}")
                
                # Show execution results if available
                if "execution_results" in output:
                    execution_results = output["execution_results"]
                    print(f"   Execution Results:")
                    for step_result in execution_results:
                        step_num = step_result.get("step_number", "?")
                        step_status = step_result.get("status", "unknown")
                        print(f"     Step {step_num}: {step_status}")
                
                results.append({
                    "plan_name": plan_name,
                    "success": True,
                    "status": status,
                    "response_time": end_time - start_time,
                    "data": data
                })
                
            else:
                print(f"❌ FAILED: HTTP {response.status_code}")
                print(f"   Response: {response.text}")
                results.append({
                    "plan_name": plan_name,
                    "success": False,
                    "error": f"HTTP {response.status_code}",
                    "response_time": end_time - start_time
                })
                
        except Exception as e:
            print(f"❌ ERROR: {e}")
            results.append({
                "plan_name": plan_name,
                "success": False,
                "error": str(e),
                "response_time": 0
            })
        
        # Small delay between tests
        time.sleep(2)
    
    return results

def test_health_endpoints():
    """Test health endpoints."""
    print("\n🏥 Testing health endpoints...")
    
    endpoints = [
        ("Simulator", SIMULATOR_PORT),
        ("Simple Infrastructure Action Agent", SIMPLE_INFRA_ACTION_PORT)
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

def get_system_state():
    """Get current system state from simulator."""
    print("\n📊 Getting system state...")
    
    try:
        response = requests.get(f"http://localhost:{SIMULATOR_PORT}/state", timeout=5)
        if response.status_code == 200:
            state = response.json()
            
            # Show summary
            edge_nodes = len(state.get("edge", {}).get("nodes", []))
            fog_nodes = len(state.get("fog", {}).get("nodes", []))
            cloud_nodes = len(state.get("cloud", {}).get("nodes", []))
            services = len(state.get("services", []))
            
            print(f"✅ System State:")
            print(f"   Edge nodes: {edge_nodes}")
            print(f"   Fog nodes: {fog_nodes}")
            print(f"   Cloud nodes: {cloud_nodes}")
            print(f"   Services: {services}")
            
            return state
        else:
            print(f"❌ Failed to get state: HTTP {response.status_code}")
            return None
    except Exception as e:
        print(f"❌ State error: {e}")
        return None

def cleanup_and_exit():
    """Cleanup function for atexit."""
    global running_processes
    if running_processes:
        stop_processes(running_processes)

def main():
    """Main test function."""
    # Register cleanup
    atexit.register(cleanup_and_exit)
    
    print("🚀 Simple Infrastructure Action Agent Test")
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
        
        # Get initial system state
        initial_state = get_system_state()
        
        # Run main tests
        results = test_infra_action_agent()
        
        # Get final system state
        print("\n📊 Final system state:")
        final_state = get_system_state()
        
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
            
            # Show which operations succeeded
            successful_operations = [r["plan_name"] for r in successful_tests]
            print(f"🔧 Successful operations: {successful_operations}")
        
        if failed_tests:
            print(f"\n❌ Failed test details:")
            for test in failed_tests:
                print(f"   - {test['plan_name']} → {test.get('error', 'Unknown error')}")
        
        print(f"\n📁 Logs saved to:")
        print(f"   - logs/test_simulator.log")
        print(f"   - logs/test_simple_infra_action.log")
        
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