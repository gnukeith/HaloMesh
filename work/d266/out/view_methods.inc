void open_prefix_view(uint32_t pos, uint32_t count, uint32_t target) {
        prefix.scope.open = &prefix_view_active;
        prefix_view_active = true;
        prefix_view_until = std::max(target, pos + (count ? count : 1u));
        prefix.scope.reopen();
        history.view_owner = this;
    }
    void consume_prefix_view() {
        prefix_view_active = false;
        if (prefix.scope.open) *prefix.scope.open = false;
        prefix.digest.fill(0);
        prefix_start = prefix_end = 0;
        cuts = {};
        prefix_view_until = 0;
        history.view_owner = nullptr;
    }
