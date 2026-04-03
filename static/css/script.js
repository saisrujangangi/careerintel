document.getElementById("uploadForm").addEventListener("submit", function () {
    document.getElementById("loader").classList.remove("hidden");
    document.querySelector(".analyze-btn").disabled = true;
    document.querySelector(".analyze-btn").innerHTML = 
        '<i class="fa-solid fa-spinner fa-spin"></i> Analyzing...';
});