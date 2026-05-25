document.addEventListener('DOMContentLoaded', function() {
    const form = document.querySelector('.prediction-form');
    const resultsSection = document.querySelector('.results');

    if (form) {
        form.addEventListener('submit', function(e) {
            // Allow form to submit but show results after page reloads
            if (resultsSection && resultsSection.classList.contains('show')) {
                resultsSection.scrollIntoView({ behavior: 'smooth' });
            }
        });
    }

    // Smooth scroll on page load if results are visible
    window.addEventListener('load', function() {
        if (resultsSection && resultsSection.classList.contains('show')) {
            setTimeout(() => {
                resultsSection.scrollIntoView({ behavior: 'smooth' });
            }, 100);
        }
    });
});
