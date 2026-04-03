const uploadForm = document.getElementById("uploadForm");

if (uploadForm) {
    uploadForm.addEventListener("submit", function () {
        const loader = document.getElementById("loader");
        const analyzeBtn = uploadForm.querySelector(".analyze-btn");

        if (loader) loader.classList.remove("hidden");
        if (analyzeBtn) {
            analyzeBtn.disabled = true;
            analyzeBtn.innerHTML = '<i class="fa-solid fa-spinner fa-spin"></i> Analyzing...';
        }
    });
}
