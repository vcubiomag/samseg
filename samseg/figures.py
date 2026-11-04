class DoNotShowFigures:
    def __str__(self):
        return 'No visualization'

    def show(self, **kwargs):
        pass

    def plot(self, what, **kwargs):
        pass

    def start_movie(self, **kwargs):
        pass

    def show_movie(self, **kwargs):
        pass


def initVisualizer(showfigs, movie):
    if showfigs or movie:
        raise NotImplementedError('samseg no longer ships a visualization tool')
    return DoNotShowFigures()
