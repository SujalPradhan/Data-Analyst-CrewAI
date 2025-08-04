#!/bin/bash

# Simple API testing script using curl

API_URL="http://localhost:8000"
SAMPLE_DIR="sample_questions"

echo "🚀 Testing Data Analyst Agent API"
echo "=================================="

# Test health endpoint
echo "📋 Testing health endpoint..."
health_response=$(curl -s "$API_URL/health")
if [[ $? -eq 0 ]]; then
    echo "✅ Health check passed: $health_response"
else
    echo "❌ Health check failed"
    exit 1
fi

echo ""

# Test each sample question
for question_file in "$SAMPLE_DIR"/*.txt; do
    if [[ -f "$question_file" ]]; then
        echo "📤 Testing: $(basename "$question_file")"
        echo "Question content:"
        echo "$(head -3 "$question_file")..."
        echo ""
        
        echo "⏳ Sending request to API..."
        start_time=$(date +%s)
        
        response=$(curl -s -X POST \
            -F "file=@$question_file" \
            "$API_URL/api/" \
            -w "HTTP_STATUS:%{http_code}")
        
        end_time=$(date +%s)
        duration=$((end_time - start_time))
        
        # Extract HTTP status
        http_status=$(echo "$response" | grep -o "HTTP_STATUS:[0-9]*" | cut -d: -f2)
        response_body=$(echo "$response" | sed 's/HTTP_STATUS:[0-9]*$//')
        
        echo "⏱️  Response time: ${duration}s"
        echo "📊 HTTP Status: $http_status"
        
        if [[ "$http_status" == "200" ]]; then
            echo "✅ Request successful!"
            echo "📋 Response preview:"
            echo "$response_body" | head -c 200
            echo "..."
            
            # Try to extract and validate the 4 elements
            if command -v jq &> /dev/null; then
                echo ""
                echo "🔍 Response analysis:"
                
                # Check if it's a valid JSON array with 4 elements
                element_count=$(echo "$response_body" | jq '. | length' 2>/dev/null)
                if [[ "$element_count" == "4" ]]; then
                    echo "✅ Correct format: 4-element array"
                    
                    # Analyze each element
                    echo "  Element 1 (int): $(echo "$response_body" | jq '.[0]' 2>/dev/null)"
                    echo "  Element 2 (string): $(echo "$response_body" | jq '.[1]' 2>/dev/null | head -c 50)..."
                    echo "  Element 3 (float): $(echo "$response_body" | jq '.[2]' 2>/dev/null)"
                    echo "  Element 4 (image): Base64 string ($(echo "$response_body" | jq '.[3]' 2>/dev/null | wc -c) chars)"
                else
                    echo "❌ Invalid format: Expected 4 elements, got $element_count"
                fi
            fi
        else
            echo "❌ Request failed!"
            echo "Error response: $response_body"
        fi
        
        echo ""
        echo "=============================================="
        echo ""
        
        # Add a small delay between requests
        sleep 2
    fi
done

echo "🏁 Testing completed!"
