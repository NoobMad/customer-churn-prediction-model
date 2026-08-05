document.addEventListener('DOMContentLoaded', () => {
    const form = document.getElementById('prediction-form');
    const btn = form.querySelector('.btn');
    
    const probText = document.getElementById('prob-text');
    const probCircle = document.getElementById('prob-circle');
    const riskStatus = document.getElementById('risk-status');
    const riskMsg = document.getElementById('risk-msg');

    form.addEventListener('submit', async (e) => {
        e.preventDefault();
        
        // UI loading state
        const originalBtnText = btn.textContent;
        btn.textContent = 'Predicting...';
        btn.disabled = true;

        // Gather data
        const formData = new FormData(form);
        const data = Object.fromEntries(formData.entries());

        // Convert types
        data.SeniorCitizen = parseInt(data.SeniorCitizen);
        data.tenure = parseInt(data.tenure);
        data.MonthlyCharges = parseFloat(data.MonthlyCharges);
        data.TotalCharges = parseFloat(data.TotalCharges);

        try {
            // Call API
            const response = await fetch('http://127.0.0.1:8000/api/predict', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify(data)
            });
            
            const result = await response.json();
            
            if (result.error) {
                riskStatus.textContent = 'Error';
                riskStatus.style.color = 'var(--danger)';
                riskMsg.textContent = result.error;
                return;
            }

            // Update UI
            const prob = result.churn_probability;
            probText.textContent = (prob * 100).toFixed(1) + '%';

            let color;
            if (prob > 0.6) {
                color = 'var(--danger)';
                riskStatus.textContent = 'High Churn Risk';
                riskStatus.style.color = color;
                riskMsg.textContent = 'This customer profile indicates a high likelihood of leaving.';
            } else if (prob > 0.4) {
                color = 'var(--warning)';
                riskStatus.textContent = 'Medium Churn Risk';
                riskStatus.style.color = color;
                riskMsg.textContent = 'This customer may be considering leaving. Monitor closely.';
            } else {
                color = 'var(--success)';
                riskStatus.textContent = 'Low Risk / Retained';
                riskStatus.style.color = color;
                riskMsg.textContent = 'This customer is likely to stay.';
            }

            probCircle.style.borderColor = color;
            probText.style.color = color;

        } catch (error) {
            console.error("Prediction failed:", error);
            riskStatus.textContent = 'Connection Error';
            riskStatus.style.color = 'var(--danger)';
            riskMsg.textContent = 'Failed to connect to the backend API. Are you running the server?';
        } finally {
            // Restore UI
            btn.textContent = originalBtnText;
            btn.disabled = false;
        }
    });
});
