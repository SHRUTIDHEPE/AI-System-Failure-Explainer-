# app.py (Main Application)
import os
import json
import logging
import requests
import openai
import time
from datetime import datetime
from flask import Flask, request, jsonify, render_template
from flask_sqlalchemy import SQLAlchemy
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address
from concurrent.futures import ThreadPoolExecutor
import redis
import schedule
import threading
from prometheus_client import Counter, Histogram, generate_latest
import psutil
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart

# Initialize Flask app
app = Flask(__name__,template_folder='template')
app.config['SECRET_KEY'] = os.environ.get('SECRET_KEY', 'dev-key-123')
app.config['SQLALCHEMY_DATABASE_URI'] = os.environ.get('DATABASE_URL', 'sqlite:///api_monitor.db')
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
app.config['OPENAI_API_KEY'] = os.environ.get('OPENAI_API_KEY', '')

# Initialize extensions
db = SQLAlchemy(app)
limiter = Limiter(app=app, key_func=get_remote_address)

# Initialize Redis for caching and rate limiting
redis_client = redis.Redis(host='localhost', port=6379, decode_responses=True)

# Thread pool for async operations
executor = ThreadPoolExecutor(max_workers=10)

# Metrics
FAILURE_COUNTER = Counter('api_failures_total', 'Total API failures', ['endpoint', 'status_code'])
RECOVERY_COUNTER = Counter('recovery_attempts_total', 'Total recovery attempts', ['endpoint', 'recovery_type'])
REQUEST_DURATION = Histogram('request_duration_seconds', 'Request duration in seconds', ['endpoint'])

# Models
class APIMonitor(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(100), nullable=False)
    endpoint = db.Column(db.String(500), nullable=False)
    method = db.Column(db.String(10), default='GET')
    headers = db.Column(db.Text, default='{}')
    body = db.Column(db.Text, default='{}')
    expected_status = db.Column(db.Integer, default=200)
    check_interval = db.Column(db.Integer, default=60)  # seconds
    is_active = db.Column(db.Boolean, default=True)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

class APIFailure(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    monitor_id = db.Column(db.Integer, db.ForeignKey('api_monitor.id'), nullable=False)
    status_code = db.Column(db.Integer)
    response_time = db.Column(db.Float)
    error_message = db.Column(db.Text)
    response_body = db.Column(db.Text)
    timestamp = db.Column(db.DateTime, default=datetime.utcnow)
    resolved = db.Column(db.Boolean, default=False)
    analysis = db.Column(db.Text)
    recovery_suggestions = db.Column(db.Text)
    recovery_attempted = db.Column(db.Boolean, default=False)
    recovery_successful = db.Column(db.Boolean, default=False)

class RecoveryAction(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    failure_id = db.Column(db.Integer, db.ForeignKey('api_failure.id'), nullable=False)
    action_type = db.Column(db.String(50))
    action_details = db.Column(db.Text)
    executed_at = db.Column(db.DateTime, default=datetime.utcnow)
    success = db.Column(db.Boolean, default=False)
    result = db.Column(db.Text)

# AI Analysis Service
class AIAnalyzer:
    def __init__(self, api_key=None):
        self.api_key = api_key or app.config['OPENAI_API_KEY']
        openai.api_key = self.api_key
        
    def analyze_failure(self, failure_data):
        """Analyze failure using AI and provide plain English explanation"""
        if not self.api_key:
            return self._fallback_analysis(failure_data)
        
        try:
            prompt = f"""
            Analyze this API failure and provide:
            1. Plain English explanation of what went wrong
            2. Likely root cause
            3. Suggested recovery actions
            
            Failure Data:
            - Status Code: {failure_data.get('status_code')}
            - Error: {failure_data.get('error_message', 'No error message')}
            - Response Body: {failure_data.get('response_body', 'Empty')[:500]}
            - Endpoint: {failure_data.get('endpoint')}
            - Method: {failure_data.get('method')}
            
            Provide response in JSON format with keys: explanation, root_cause, recovery_suggestions (array).
            """
            
            response = openai.ChatCompletion.create(
                model="gpt-3.5-turbo",
                messages=[
                    {"role": "system", "content": "You are an API reliability engineer analyzing failures."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.3,
                max_tokens=500
            )
            
            return json.loads(response.choices[0].message.content)
            
        except Exception as e:
            logging.error(f"AI analysis failed: {e}")
            return self._fallback_analysis(failure_data)
    
    def _fallback_analysis(self, failure_data):
        """Fallback analysis when AI is unavailable"""
        status_code = failure_data.get('status_code', 0)
        
        explanations = {
            400: "Bad Request - The server cannot process the request due to client error",
            401: "Unauthorized - Authentication is required and has failed",
            403: "Forbidden - The server understood the request but refuses to authorize it",
            404: "Not Found - The requested resource could not be found",
            429: "Too Many Requests - Rate limiting has been applied",
            500: "Internal Server Error - The server encountered an unexpected condition",
            502: "Bad Gateway - The server received an invalid response",
            503: "Service Unavailable - The server is currently unavailable",
            504: "Gateway Timeout - The server did not receive a timely response"
        }
        
        explanation = explanations.get(status_code, "Unknown error occurred")
        
        return {
            "explanation": explanation,
            "root_cause": f"HTTP Status {status_code}",
            "recovery_suggestions": [
                "Check if the API endpoint is correctly configured",
                "Verify authentication credentials if required",
                "Check server logs for detailed error information",
                "Retry the request after a short delay"
            ]
        }

# Recovery Engine
class RecoveryEngine:
    def __init__(self):
        self.recovery_strategies = {
            'retry': self._retry_strategy,
            'circuit_breaker': self._circuit_breaker_strategy,
            'fallback': self._fallback_strategy,
            'degraded_service': self._degraded_service_strategy,
            'restart_service': self._restart_service_strategy
        }
    
    def attempt_recovery(self, failure, monitor):
        """Attempt automatic recovery based on failure analysis"""
        suggestions = json.loads(failure.recovery_suggestions) if failure.recovery_suggestions else []
        
        for suggestion in suggestions[:3]:  # Try first 3 suggestions
            for strategy_name, strategy_func in self.recovery_strategies.items():
                if strategy_name in suggestion.lower():
                    try:
                        success, result = strategy_func(failure, monitor)
                        
                        # Log recovery action
                        action = RecoveryAction(
                            failure_id=failure.id,
                            action_type=strategy_name,
                            action_details=str(suggestion),
                            success=success,
                            result=result
                        )
                        db.session.add(action)
                        db.session.commit()
                        
                        RECOVERY_COUNTER.labels(
                            endpoint=monitor.endpoint,
                            recovery_type=strategy_name
                        ).inc()
                        
                        if success:
                            failure.recovery_successful = True
                            failure.resolved = True
                            db.session.commit()
                            return True
                    except Exception as e:
                        logging.error(f"Recovery failed: {e}")
        
        return False
    
    def _retry_strategy(self, failure, monitor, max_retries=3):
        """Simple retry strategy with exponential backoff"""
        for i in range(max_retries):
            try:
                time.sleep(2 ** i)  # Exponential backoff
                response = self._make_request(monitor)
                
                if response.status_code == monitor.expected_status:
                    return True, f"Success on retry {i+1}"
            except Exception as e:
                logging.error(f"Retry {i+1} failed: {e}")
        
        return False, f"All {max_retries} retries failed"
    
    def _circuit_breaker_strategy(self, failure, monitor):
        """Circuit breaker pattern implementation"""
        # Implement circuit breaker logic
        failure_key = f"circuit_breaker:{monitor.endpoint}"
        failure_count = redis_client.incr(failure_key)
        
        if failure_count >= 5:
            redis_client.expire(failure_key, 300)  # 5 minutes cooldown
            return True, "Circuit breaker activated - requests blocked for 5 minutes"
        
        redis_client.expire(failure_key, 60)
        return False, f"Failure count: {failure_count}"
    
    def _fallback_strategy(self, failure, monitor):
        """Fallback to cached response or alternative service"""
        cached_response = redis_client.get(f"cache:{monitor.endpoint}")
        
        if cached_response:
            return True, "Serving cached response as fallback"
        
        return False, "No cached response available"
    
    def _degraded_service_strategy(self, failure, monitor):
        """Degrade service gracefully"""
        return True, "Service operating in degraded mode - limited functionality"
    
    def _restart_service_strategy(self, failure, monitor):
        """Attempt to restart a service (simulated)"""
        # In production, this would integrate with your deployment system
        return False, "Service restart requires manual intervention"
    
    def _make_request(self, monitor):
        """Make HTTP request for recovery testing"""
        headers = json.loads(monitor.headers) if monitor.headers else {}
        
        if monitor.method.upper() == 'GET':
            return requests.get(monitor.endpoint, headers=headers, timeout=10)
        elif monitor.method.upper() == 'POST':
            body = json.loads(monitor.body) if monitor.body else {}
            return requests.post(monitor.endpoint, json=body, headers=headers, timeout=10)
        else:
            return requests.request(monitor.method, monitor.endpoint, headers=headers, timeout=10)

# Monitoring Service
class MonitoringService:
    def __init__(self):
        self.analyzer = AIAnalyzer()
        self.recovery_engine = RecoveryEngine()
        self._stop_monitoring = False
    
    def start_monitoring(self):
        """Start background monitoring thread"""
        self.monitoring_thread = threading.Thread(target=self._monitoring_loop)
        self.monitoring_thread.daemon = True
        self.monitoring_thread.start()
    
    def stop_monitoring(self):
        """Stop monitoring"""
        self._stop_monitoring = True
    
    def _monitoring_loop(self):
        """Main monitoring loop"""
        while not self._stop_monitoring:
            try:
                self.check_all_endpoints()
                time.sleep(10)  # Check every 10 seconds
            except Exception as e:
                logging.error(f"Monitoring loop error: {e}")
                time.sleep(30)
    
    def check_all_endpoints(self):
        """Check all registered API endpoints"""
        with app.app_context():
            monitors = APIMonitor.query.filter_by(is_active=True).all()
            
            for monitor in monitors:
                # Check if it's time to check this endpoint
                last_check_key = f"last_check:{monitor.id}"
                last_check = redis_client.get(last_check_key)
                
                if last_check and time.time() - float(last_check) < monitor.check_interval:
                    continue
                
                # Perform the check
                self.check_endpoint(monitor)
                redis_client.set(last_check_key, str(time.time()))
    
    def check_endpoint(self, monitor):
        """Check a single endpoint"""
        start_time = time.time()
        
        try:
            # Make the request
            headers = json.loads(monitor.headers) if monitor.headers else {}
            body = json.loads(monitor.body) if monitor.body else {}
            
            with REQUEST_DURATION.labels(endpoint=monitor.endpoint).time():
                if monitor.method.upper() == 'GET':
                    response = requests.get(
                        monitor.endpoint, 
                        headers=headers, 
                        timeout=10
                    )
                elif monitor.method.upper() == 'POST':
                    response = requests.post(
                        monitor.endpoint, 
                        json=body, 
                        headers=headers, 
                        timeout=10
                    )
                else:
                    response = requests.request(
                        monitor.method,
                        monitor.endpoint,
                        json=body if body else None,
                        headers=headers,
                        timeout=10
                    )
                
                response_time = time.time() - start_time
                
                # Check if request was successful
                if response.status_code != monitor.expected_status:
                    self.handle_failure(
                        monitor=monitor,
                        status_code=response.status_code,
                        response_time=response_time,
                        error_message=f"Unexpected status code: {response.status_code}",
                        response_body=response.text[:1000]
                    )
                    FAILURE_COUNTER.labels(
                        endpoint=monitor.endpoint,
                        status_code=response.status_code
                    ).inc()
                
                # Cache successful response for fallback
                redis_client.setex(
                    f"cache:{monitor.endpoint}",
                    300,  # 5 minutes TTL
                    response.text[:5000]
                )
                
        except requests.exceptions.RequestException as e:
            response_time = time.time() - start_time
            self.handle_failure(
                monitor=monitor,
                status_code=0,
                response_time=response_time,
                error_message=str(e),
                response_body=""
            )
            FAILURE_COUNTER.labels(
                endpoint=monitor.endpoint,
                status_code=0
            ).inc()
    
    def handle_failure(self, monitor, status_code, response_time, error_message, response_body):
        """Handle API failure - analyze and attempt recovery"""
        with app.app_context():
            # Create failure record
            failure = APIFailure(
                monitor_id=monitor.id,
                status_code=status_code,
                response_time=response_time,
                error_message=error_message,
                response_body=response_body
            )
            db.session.add(failure)
            db.session.commit()
            
            # Analyze with AI
            failure_data = {
                'status_code': status_code,
                'error_message': error_message,
                'response_body': response_body,
                'endpoint': monitor.endpoint,
                'method': monitor.method
            }
            
            analysis = self.analyzer.analyze_failure(failure_data)
            
            # Update failure with analysis
            failure.analysis = json.dumps(analysis.get('explanation', ''))
            failure.recovery_suggestions = json.dumps(analysis.get('recovery_suggestions', []))
            
            # Attempt automatic recovery
            recovery_successful = self.recovery_engine.attempt_recovery(failure, monitor)
            failure.recovery_attempted = True
            failure.recovery_successful = recovery_successful
            
            db.session.commit()
            
            # Send notification if recovery failed
            if not recovery_successful:
                self.send_notification(failure, monitor, analysis)
            
            return failure
    
    def send_notification(self, failure, monitor, analysis):
        """Send notification about unresolved failure"""
        # Email notification (simplified)
        if app.config.get('SMTP_ENABLED'):
            try:
                msg = MIMEMultipart()
                msg['From'] = app.config['SMTP_FROM']
                msg['To'] = app.config.get('ADMIN_EMAIL', 'admin@example.com')
                msg['Subject'] = f"API Failure Alert: {monitor.name}"
                
                body = f"""
                API Failure Detected!
                
                Monitor: {monitor.name}
                Endpoint: {monitor.endpoint}
                Time: {failure.timestamp}
                Status Code: {failure.status_code}
                
                Analysis: {analysis.get('explanation', 'No analysis available')}
                
                Suggested Actions:
                {chr(10).join(analysis.get('recovery_suggestions', ['No suggestions']))}
                
                Please investigate immediately.
                """
                
                msg.attach(MIMEText(body, 'plain'))
                
                with smtplib.SMTP(app.config['SMTP_HOST'], app.config['SMTP_PORT']) as server:
                    server.starttls()
                    server.login(app.config['SMTP_USER'], app.config['SMTP_PASSWORD'])
                    server.send_message(msg)
                    
            except Exception as e:
                logging.error(f"Failed to send notification: {e}")

# Initialize services
monitoring_service = MonitoringService()

# Routes
@app.route('/')
def index():
    """Dashboard"""
    stats = {
        'total_monitors': APIMonitor.query.count(),
        'active_monitors': APIMonitor.query.filter_by(is_active=True).count(),
        'total_failures': APIFailure.query.count(),
        'unresolved_failures': APIFailure.query.filter_by(resolved=False).count(),
        'successful_recoveries': APIFailure.query.filter_by(recovery_successful=True).count()
    }
    
    recent_failures = APIFailure.query.order_by(APIFailure.timestamp.desc()).limit(10).all()
    
    return render_template('dashboard.html', stats=stats, failures=recent_failures)

@app.route('/api/monitors', methods=['GET', 'POST'])
@limiter.limit("100 per minute")
def manage_monitors():
    """Manage API monitors"""
    if request.method == 'POST':
        data = request.json
        
        monitor = APIMonitor(
            name=data['name'],
            endpoint=data['endpoint'],
            method=data.get('method', 'GET'),
            headers=json.dumps(data.get('headers', {})),
            body=json.dumps(data.get('body', {})),
            expected_status=data.get('expected_status', 200),
            check_interval=data.get('check_interval', 60),
            is_active=data.get('is_active', True)
        )
        
        db.session.add(monitor)
        db.session.commit()
        
        return jsonify({
            'message': 'Monitor created',
            'monitor_id': monitor.id
        }), 201
    
    monitors = APIMonitor.query.all()
    return jsonify([{
        'id': m.id,
        'name': m.name,
        'endpoint': m.endpoint,
        'is_active': m.is_active
    } for m in monitors])

@app.route('/api/monitors/<int:monitor_id>', methods=['GET', 'PUT', 'DELETE'])
def manage_monitor(monitor_id):
    """Manage specific monitor"""
    monitor = APIMonitor.query.get_or_404(monitor_id)
    
    if request.method == 'PUT':
        data = request.json
        monitor.name = data.get('name', monitor.name)
        monitor.endpoint = data.get('endpoint', monitor.endpoint)
        monitor.is_active = data.get('is_active', monitor.is_active)
        db.session.commit()
        return jsonify({'message': 'Monitor updated'})
    
    elif request.method == 'DELETE':
        db.session.delete(monitor)
        db.session.commit()
        return jsonify({'message': 'Monitor deleted'})
    
    return jsonify({
        'id': monitor.id,
        'name': monitor.name,
        'endpoint': monitor.endpoint,
        'method': monitor.method,
        'headers': json.loads(monitor.headers),
        'body': json.loads(monitor.body),
        'expected_status': monitor.expected_status,
        'check_interval': monitor.check_interval,
        'is_active': monitor.is_active,
        'created_at': monitor.created_at.isoformat()
    })

@app.route('/api/failures')
def get_failures():
    """Get API failures"""
    page = request.args.get('page', 1, type=int)
    per_page = request.args.get('per_page', 20, type=int)
    
    failures = APIFailure.query.order_by(APIFailure.timestamp.desc()).paginate(
        page=page, per_page=per_page, error_out=False
    )
    
    return jsonify({
        'failures': [{
            'id': f.id,
            'monitor_id': f.monitor_id,
            'status_code': f.status_code,
            'response_time': f.response_time,
            'error_message': f.error_message,
            'timestamp': f.timestamp.isoformat(),
            'resolved': f.resolved,
            'analysis': json.loads(f.analysis) if f.analysis else None,
            'recovery_suggestions': json.loads(f.recovery_suggestions) if f.recovery_suggestions else None,
            'recovery_successful': f.recovery_successful
        } for f in failures.items],
        'total': failures.total,
        'pages': failures.pages,
        'current_page': failures.page
    })

@app.route('/api/recovery/<int:failure_id>', methods=['POST'])
def trigger_recovery(failure_id):
    """Manually trigger recovery for a failure"""
    failure = APIFailure.query.get_or_404(failure_id)
    monitor = APIMonitor.query.get(failure.monitor_id)
    
    if not monitor:
        return jsonify({'error': 'Monitor not found'}), 404
    
    success = monitoring_service.recovery_engine.attempt_recovery(failure, monitor)
    
    return jsonify({
        'success': success,
        'message': 'Recovery attempted successfully' if success else 'Recovery failed'
    })

@app.route('/api/analyze', methods=['POST'])
def analyze_failure():
    """Analyze a failure manually"""
    data = request.json
    
    analysis = monitoring_service.analyzer.analyze_failure(data)
    
    return jsonify({
        'analysis': analysis,
        'timestamp': datetime.utcnow().isoformat()
    })

@app.route('/api/health')
def health_check():
    """Health check endpoint"""
    system_health = {
        'status': 'healthy',
        'timestamp': datetime.utcnow().isoformat(),
        'database': 'connected' if db.session.execute('SELECT 1').first() else 'disconnected',
        'redis': 'connected' if redis_client.ping() else 'disconnected',
        'monitoring': monitoring_service.monitoring_thread.is_alive() if hasattr(monitoring_service, 'monitoring_thread') else 'not started',
        'memory_usage': psutil.Process().memory_percent(),
        'cpu_usage': psutil.cpu_percent(interval=1)
    }
    
    return jsonify(system_health)

@app.route('/api/metrics')
def metrics():
    """Prometheus metrics endpoint"""
    return generate_latest(), 200, {'Content-Type': 'text/plain'}

@app.route('/api/test', methods=['POST'])
def test_endpoint():
    """Test an endpoint manually"""
    data = request.json
    
    try:
        start_time = time.time()
        
        if data.get('method', 'GET').upper() == 'GET':
            response = requests.get(
                data['endpoint'],
                headers=data.get('headers', {}),
                timeout=10
            )
        else:
            response = requests.request(
                data.get('method', 'GET'),
                data['endpoint'],
                json=data.get('body', {}),
                headers=data.get('headers', {}),
                timeout=10
            )
        
        response_time = time.time() - start_time
        
        return jsonify({
            'status_code': response.status_code,
            'response_time': response_time,
            'headers': dict(response.headers),
            'body': response.text[:5000],
            'success': response.status_code == data.get('expected_status', 200)
        })
        
    except Exception as e:
        return jsonify({
            'error': str(e),
            'success': False
        }), 500

# Error handlers
@app.errorhandler(429)
def ratelimit_handler(e):
    return jsonify({
        'error': 'Rate limit exceeded',
        'message': str(e.description)
    }), 429

@app.errorhandler(500)
def internal_error(e):
    return jsonify({
        'error': 'Internal server error',
        'message': 'An unexpected error occurred'
    }), 500

# Initialize database and start monitoring
with app.app_context():
    db.create_all()
    
    # Start monitoring in background
    if not hasattr(app, 'monitoring_started'):
        monitoring_service.start_monitoring()
        app.monitoring_started = True

if __name__ == '__main__':
    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    app.run(debug=True, host='0.0.0.0', port=5000)