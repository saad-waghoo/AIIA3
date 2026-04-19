const resultsGrid = document.getElementById("resultsGrid");

if (resultsGrid) {
  const emptyState = document.getElementById("emptyState");
  const viewerSection = document.getElementById("viewerSection");
  const searchForm = document.getElementById("searchForm");
  const searchInput = document.getElementById("searchInput");
  const pageSizeInput = document.getElementById("pageSizeInput");
  const searchButton = document.getElementById("searchButton");
  const totalCount = document.getElementById("totalCount");
  const filteredCount = document.getElementById("filteredCount");
  const recordTemplate = document.getElementById("recordTemplate");

  const selectedImage = document.getElementById("selectedImage");
  const selectedImageFallback = document.getElementById("selectedImageFallback");
  const selectedCaptionHeadline = document.getElementById("selectedCaptionHeadline");
  const selectedCaptions = document.getElementById("selectedCaptions");
  const selectedProcessedText = document.getElementById("selectedProcessedText");
  const selectedUnigramChips = document.getElementById("selectedUnigramChips");
  const selectedBigramChips = document.getElementById("selectedBigramChips");
  const selectedUnigramScores = document.getElementById("selectedUnigramScores");
  const selectedBigramScores = document.getElementById("selectedBigramScores");
  const viewerCounter = document.getElementById("viewerCounter");
  const prevButton = document.getElementById("prevButton");
  const nextButton = document.getElementById("nextButton");
  const pagePrevButton = document.getElementById("pagePrevButton");
  const pageNextButton = document.getElementById("pageNextButton");

  let currentRecords = [];
  let selectedIndex = 0;
  let isLoading = false;
  let currentPage = 1;
  let totalPages = 1;

  async function loadRecords(page = currentPage) {
    if (isLoading) {
      return;
    }

    isLoading = true;
    searchButton.textContent = "Loading...";
    searchButton.disabled = true;
    pagePrevButton.disabled = true;
    pageNextButton.disabled = true;

    try {
      const query = encodeURIComponent(searchInput.value.trim());
      const pageSize = encodeURIComponent(pageSizeInput.value);
      const response = await fetch(
        `/api/records?q=${query}&page_size=${pageSize}&page=${page}&_=${Date.now()}`,
        { cache: "no-store" }
      );
      const payload = await response.json();

      if (!response.ok) {
        resultsGrid.innerHTML = `<div class="empty-state">${payload.error || "Unable to load demo data."}</div>`;
        emptyState.classList.add("hidden");
        viewerSection.classList.add("hidden");
        return;
      }

      totalCount.textContent = payload.total;
      filteredCount.textContent = payload.total_filtered;
      currentRecords = payload.records;
      currentPage = payload.page;
      totalPages = payload.total_pages;
      selectedIndex = 0;
      renderGallery();
    } catch (error) {
      resultsGrid.innerHTML = `<div class="empty-state">Unable to load demo data.</div>`;
      emptyState.classList.add("hidden");
      viewerSection.classList.add("hidden");
    } finally {
      isLoading = false;
      searchButton.textContent = "Search";
      searchButton.disabled = false;
      pagePrevButton.disabled = currentPage <= 1;
      pageNextButton.disabled = currentPage >= totalPages;
    }
  }

  function renderGallery() {
    resultsGrid.innerHTML = "";

    if (!currentRecords.length) {
      emptyState.classList.remove("hidden");
      viewerSection.classList.add("hidden");
      return;
    }

    emptyState.classList.add("hidden");
    viewerSection.classList.remove("hidden");

    currentRecords.forEach((record, index) => {
      const fragment = recordTemplate.content.cloneNode(true);
      const button = fragment.querySelector(".thumb-card");
      const image = fragment.querySelector(".record-image");
      const fallback = fragment.querySelector(".image-fallback");

      if (record.image_url) {
        image.src = record.image_url;
        image.addEventListener("error", () => {
          image.classList.add("hidden");
          fallback.classList.remove("hidden");
        });
      } else {
        image.classList.add("hidden");
        fallback.classList.remove("hidden");
      }

      populateChips(fragment.querySelector(".unigram-chips"), record.unigram_keywords.slice(0, 3));
      button.addEventListener("click", () => setSelectedIndex(index));

      if (index === selectedIndex) {
        button.classList.add("active");
      }

      resultsGrid.appendChild(fragment);
    });

    updateSelectedRecord();
  }

  function setSelectedIndex(index) {
    if (!currentRecords.length) {
      return;
    }

    selectedIndex = (index + currentRecords.length) % currentRecords.length;
    renderGallery();
  }

  function updateSelectedRecord() {
    const record = currentRecords[selectedIndex];
    if (!record) {
      return;
    }

    selectedCaptionHeadline.textContent = buildHeadline(record);
    selectedCaptions.textContent = record.original_captions;
    selectedProcessedText.textContent = record.processed_text;
    selectedUnigramScores.textContent = record.unigram_keyword_scores;
    selectedBigramScores.textContent = record.bigram_keyword_scores;
    viewerCounter.textContent = `${selectedIndex + 1} / ${currentRecords.length}`;

    populateChips(selectedUnigramChips, record.unigram_keywords);
    populateChips(selectedBigramChips, record.bigram_keywords);

    if (record.image_url) {
      selectedImage.classList.remove("hidden");
      selectedImageFallback.classList.add("hidden");
      selectedImage.src = record.image_url;
      selectedImage.onerror = () => {
        selectedImage.classList.add("hidden");
        selectedImageFallback.classList.remove("hidden");
      };
    } else {
      selectedImage.classList.add("hidden");
      selectedImageFallback.classList.remove("hidden");
    }
  }

  function buildHeadline(record) {
    if (record.unigram_keywords && record.unigram_keywords.length) {
      return record.unigram_keywords.join(", ");
    }
    return "Image caption summary";
  }

  function populateChips(container, items) {
    container.innerHTML = "";
    items.forEach((item) => {
      const chip = document.createElement("span");
      chip.className = "chip";
      chip.textContent = item;
      container.appendChild(chip);
    });
  }

  searchForm.addEventListener("submit", (event) => {
    event.preventDefault();
    currentPage = 1;
    loadRecords(1);
  });
  searchInput.addEventListener("keydown", (event) => {
    if (event.key === "Enter") {
      event.preventDefault();
      currentPage = 1;
      loadRecords(1);
    }
  });
  pageSizeInput.addEventListener("change", () => {
    currentPage = 1;
    loadRecords(1);
  });
  prevButton.addEventListener("click", () => setSelectedIndex(selectedIndex - 1));
  nextButton.addEventListener("click", () => setSelectedIndex(selectedIndex + 1));
  pagePrevButton.addEventListener("click", () => {
    if (currentPage > 1) {
      loadRecords(currentPage - 1);
    }
  });
  pageNextButton.addEventListener("click", () => {
    if (currentPage < totalPages) {
      loadRecords(currentPage + 1);
    }
  });
  document.addEventListener("keydown", (event) => {
    if (event.key === "ArrowLeft") {
      setSelectedIndex(selectedIndex - 1);
    }
    if (event.key === "ArrowRight") {
      setSelectedIndex(selectedIndex + 1);
    }
  });

  loadRecords();
}
